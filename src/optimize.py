from pathlib import Path
import logging
import yaml
import numpy as np
import pandas as pd
import geopandas as gpd
import pulp
from scipy.spatial.distance import cdist
from spopt.locate import MCLP

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

INTERIM_DIR = Path("data/interim")
PROCESSED_DIR = Path("data/processed")


def load_config(path: str = "config/params.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _get_milp_solver():
    """Return HiGHS solver if available, otherwise fall back to bundled CBC solver."""
    if pulp.HiGHS(msg=False).available():
        return pulp.HiGHS(msg=False)
    return pulp.PULP_CBC_CMD(msg=False)


def filter_candidate_sites(
    scored_hex: gpd.GeoDataFrame,
    facilities: gpd.GeoDataFrame,
    existing_buffer_m: float = 1000.0,
    min_candidate_pop: float = 50.0,
) -> gpd.GeoDataFrame:
    """Select feasible candidate H3 sites away from existing facilities and on inhabited land."""
    existing_union = facilities.geometry.buffer(existing_buffer_m).union_all()
    centroids = scored_hex.geometry.centroid

    not_near_existing = ~centroids.within(existing_union)
    inhabited_land = scored_hex["population"] >= min_candidate_pop

    candidates = scored_hex[not_near_existing & inhabited_land].copy().reset_index(drop=True)
    logger.info(
        f"Filtered {len(candidates):,} feasible candidate hexagons "
        f"(>= {existing_buffer_m:.0f}m from existing facilities, pop >= {min_candidate_pop:.0f})"
    )
    return candidates


def solve_mclp_for_threshold(
    scored_hex: gpd.GeoDataFrame,
    candidates: gpd.GeoDataFrame,
    cand_od: pd.DataFrame,
    service_radius_min: float,
    p_facilities: int,
    min_spacing_m: float,
) -> tuple[list[str], pd.DataFrame]:
    """
    Solve the Maximal Covering Location Problem (MCLP) for a given travel-time threshold
    and pairwise minimum spacing constraint.
    """
    underserved = scored_hex[scored_hex["min_travel_time_min"] > service_radius_min].copy().reset_index(drop=True)
    if underserved.empty:
        return [], pd.DataFrame()

    demand_ids = underserved["h3_index"].tolist()
    cand_ids = candidates["h3_index"].tolist()
    demand_idx_map = {h: i for i, h in enumerate(demand_ids)}
    cand_idx_map = {h: j for j, h in enumerate(cand_ids)}

    # Keep only OD pairs connecting underserved demand cells to feasible candidates within radius
    sub_od = cand_od[
        (cand_od["demand_h3"].isin(demand_idx_map))
        & (cand_od["candidate_h3"].isin(cand_idx_map))
        & (cand_od["travel_time_min"] <= service_radius_min)
    ].copy()

    # Build dense cost matrix (initialize unreachable pairs to 9999.0 min)
    cost_matrix = np.full((len(demand_ids), len(cand_ids)), 9999.0, dtype=float)
    d_rows = sub_od["demand_h3"].map(demand_idx_map).to_numpy()
    c_cols = sub_od["candidate_h3"].map(cand_idx_map).to_numpy()
    cost_matrix[d_rows, c_cols] = sub_od["travel_time_min"].to_numpy(dtype=float)

    weights = underserved["population"].to_numpy(dtype=float)

    mclp = MCLP.from_cost_matrix(
        cost_matrix=cost_matrix,
        weights=weights,
        service_radius=service_radius_min,
        p_facilities=p_facilities,
        name=f"MCLP_{int(service_radius_min)}min",
    )

    # Inject pairwise minimum spacing constraints (y_j + y_k <= 1 if distance < min_spacing_m)
    coords = candidates[["centroid_x", "centroid_y"]].to_numpy()
    dist_mat = cdist(coords, coords)
    close_i, close_j = np.where((dist_mat < min_spacing_m) & (np.triu(np.ones_like(dist_mat, dtype=bool), k=1)))

    for i, j in zip(close_i, close_j):
        mclp.problem += (mclp.fac_vars[int(i)] + mclp.fac_vars[int(j)] <= 1, f"spacing_{i}_{j}")

    solver = _get_milp_solver()
    mclp.solve(solver)

    selected_indices = [
        j for j, var in enumerate(mclp.fac_vars) if pulp.value(var) is not None and pulp.value(var) > 0.5
    ]
    selected_h3 = [cand_ids[j] for j in selected_indices]

    # Order selected sites greedily by marginal newly captured population for clear executive ranking
    remaining_uncovered = np.ones(len(demand_ids), dtype=bool)
    ordered_h3 = []
    site_stats = []

    pool = list(zip(selected_indices, selected_h3))
    while pool:
        best_gain = -1.0
        best_item = None
        best_mask = None
        for idx_col, h3_code in pool:
            reachable = (cost_matrix[:, idx_col] <= service_radius_min) & remaining_uncovered
            gain = float(weights[reachable].sum())
            if gain > best_gain:
                best_gain = gain
                best_item = (idx_col, h3_code)
                best_mask = reachable

        idx_col, h3_code = best_item
        standalone_mask = cost_matrix[:, idx_col] <= service_radius_min
        standalone_pop = float(weights[standalone_mask].sum())

        ordered_h3.append(h3_code)
        site_stats.append(
            {
                "site_rank": len(ordered_h3),
                "h3_index": h3_code,
                "marginal_newly_covered_pop": round(best_gain, 0),
                "standalone_underserved_pop": round(standalone_pop, 0),
                "newly_covered_hex_count": int(best_mask.sum()),
            }
        )
        remaining_uncovered &= ~best_mask
        pool.remove(best_item)

    return ordered_h3, pd.DataFrame(site_stats)


def evaluate_post_intervention(
    scored_hex: gpd.GeoDataFrame,
    cand_od: pd.DataFrame,
    selected_h3: list[str],
    service_radius_min: float,
) -> tuple[gpd.GeoDataFrame, pd.DataFrame]:
    """Compute updated travel times per hexagon and a before-vs.-after executive impact table."""
    updated = scored_hex.copy()

    # Map minimum travel time from every demand hexagon to each of the 3 proposed sites
    sub_od = cand_od[cand_od["candidate_h3"].isin(selected_h3)].copy()
    for rank, site_h3 in enumerate(selected_h3, start=1):
        col_name = f"time_to_site_{rank}_min"
        site_times = (
            sub_od[sub_od["candidate_h3"] == site_h3]
            .groupby("demand_h3")["travel_time_min"]
            .min()
        )
        updated[col_name] = updated["h3_index"].map(site_times).fillna(np.inf)

    site_cols = [f"time_to_site_{r}_min" for r in range(1, len(selected_h3) + 1)]
    updated["best_new_site_time_min"] = updated[site_cols].min(axis=1)
    updated["post_min_travel_time_min"] = np.minimum(
        updated["min_travel_time_min"], updated["best_new_site_time_min"]
    )
    updated["time_saved_min"] = (
        updated["min_travel_time_min"] - updated["post_min_travel_time_min"]
    ).clip(lower=0.0)
    updated["newly_covered_15min"] = updated["is_underserved_15min"] & (
        updated["post_min_travel_time_min"] <= service_radius_min
    )
    updated["post_is_underserved_15min"] = updated["post_min_travel_time_min"] > service_radius_min

    # Before-vs.-After Executive Impact Metrics
    tot_pop = float(updated["population"].sum())
    base_served = float(updated.loc[~updated["is_underserved_15min"], "population"].sum())
    post_served = float(updated.loc[~updated["post_is_underserved_15min"], "population"].sum())
    net_new_pop = post_served - base_served

    base_underserved = tot_pop - base_served
    post_underserved = tot_pop - post_served
    underserved_reduction_pct = (net_new_pop / base_underserved * 100.0) if base_underserved > 0 else 0.0

    # Mean travel time across originally underserved hexagons (population-weighted)
    u_mask = updated["is_underserved_15min"]
    base_u_time = float(np.average(updated.loc[u_mask, "min_travel_time_min"], weights=updated.loc[u_mask, "population"]))
    post_u_time = float(np.average(updated.loc[u_mask, "post_min_travel_time_min"], weights=updated.loc[u_mask, "population"]))

    # State-wide population-weighted mean drive time
    base_all_time = float(np.average(updated["min_travel_time_min"], weights=updated["population"]))
    post_all_time = float(np.average(updated["post_min_travel_time_min"], weights=updated["population"]))

    impact_df = pd.DataFrame(
        [
            {
                "metric": "Population within 15-min drive",
                "baseline": f"{base_served:,.0f} ({base_served / tot_pop * 100:.2f}%)",
                "with_3_optimal_sites": f"{post_served:,.0f} ({post_served / tot_pop * 100:.2f}%)",
                "net_change": f"+{net_new_pop:,.0f} (+{net_new_pop / tot_pop * 100:.2f} pp)",
            },
            {
                "metric": "Underserved population (>15-min drive)",
                "baseline": f"{base_underserved:,.0f}",
                "with_3_optimal_sites": f"{post_underserved:,.0f}",
                "net_change": f"-{net_new_pop:,.0f} (-{underserved_reduction_pct:.1f}%)",
            },
            {
                "metric": "Mean drive time (underserved areas)",
                "baseline": f"{base_u_time:.2f} min",
                "with_3_optimal_sites": f"{post_u_time:.2f} min",
                "net_change": f"-{base_u_time - post_u_time:.2f} min (-{(base_u_time - post_u_time) / base_u_time * 100:.1f}%)",
            },
            {
                "metric": "Mean drive time (state-wide weighted)",
                "baseline": f"{base_all_time:.2f} min",
                "with_3_optimal_sites": f"{post_all_time:.2f} min",
                "net_change": f"-{base_all_time - post_all_time:.2f} min",
            },
        ]
    )

    return updated, impact_df


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    cfg = load_config()

    p_budget = int(cfg["optimization"]["new_facilities_budget"])
    primary_radius = float(cfg["optimization"]["service_radius_minutes"])
    min_spacing_m = float(cfg["optimization"]["min_spacing_meters"])

    scored_hex = gpd.read_parquet(PROCESSED_DIR / "accessibility_scores.parquet")
    facilities = gpd.read_parquet(PROCESSED_DIR / "facilities_scored.parquet")
    cand_od = pd.read_parquet(INTERIM_DIR / "candidate_od_times.parquet")

    candidates = filter_candidate_sites(scored_hex, facilities, existing_buffer_m=1000.0, min_candidate_pop=50.0)

    # 1. Solve primary scenario (15-min service radius, p = 3)
    logger.info(f"Solving MCLP optimization for p={p_budget} facilities at {primary_radius:.0f}-min threshold...")
    selected_h3, site_stats = solve_mclp_for_threshold(
        scored_hex=scored_hex,
        candidates=candidates,
        cand_od=cand_od,
        service_radius_min=primary_radius,
        p_facilities=p_budget,
        min_spacing_m=min_spacing_m,
    )

    updated_hex, impact_df = evaluate_post_intervention(
        scored_hex=scored_hex,
        cand_od=cand_od,
        selected_h3=selected_h3,
        service_radius_min=primary_radius,
    )

    # Build enriched GeoDataFrame for the Top 3 Optimal Sites
    sites_gdf = candidates[candidates["h3_index"].isin(selected_h3)].merge(site_stats, on="h3_index")
    sites_gdf = sites_gdf.sort_values("site_rank").reset_index(drop=True)
    sites_gdf["site_label"] = [
        f"Site {r}: {lga}" for r, lga in zip(sites_gdf["site_rank"], sites_gdf["lga_name"])
    ]

    # Save optimal sites in WGS84 GeoJSON (standard for web maps & README reporting)
    sites_export_cols = [
        "site_rank",
        "site_label",
        "h3_index",
        "lga_name",
        "population",
        "min_travel_time_min",
        "vulnerability_index",
        "marginal_newly_covered_pop",
        "standalone_underserved_pop",
        "newly_covered_hex_count",
        "centroid_lat",
        "centroid_lon",
        "centroid_x",
        "centroid_y",
        "geometry",
    ]
    sites_wgs84 = sites_gdf[sites_export_cols].to_crs("EPSG:4326")
    sites_out = PROCESSED_DIR / "optimal_sites_top3.geojson"
    sites_wgs84.to_file(sites_out, driver="GeoJSON")
    logger.info(f"Saved Top 3 optimal facility locations -> {sites_out}")

    # Save post-intervention hexagon scores for interactive Streamlit simulation
    post_hex_out = PROCESSED_DIR / "post_intervention_scores.parquet"
    updated_hex.to_parquet(post_hex_out)
    logger.info(f"Saved post-intervention hexagon simulation table -> {post_hex_out}")

    impact_out = PROCESSED_DIR / "optimization_impact_summary.csv"
    impact_df.to_csv(impact_out, index=False)
    logger.info(f"Saved before-vs.-after executive impact summary -> {impact_out}")

    # 2. Sensitivity Analysis across 10-, 15-, and 20-minute thresholds
    logger.info("Running sensitivity analysis across 10-, 15-, and 20-minute thresholds...")
    sens_rows = []
    for thresh in [10.0, 15.0, 20.0]:
        s_h3, s_stats = solve_mclp_for_threshold(
            scored_hex=scored_hex,
            candidates=candidates,
            cand_od=cand_od,
            service_radius_min=thresh,
            p_facilities=p_budget,
            min_spacing_m=min_spacing_m,
        )
        u_base = float(scored_hex.loc[scored_hex["min_travel_time_min"] > thresh, "population"].sum())
        captured = float(s_stats["marginal_newly_covered_pop"].sum()) if not s_stats.empty else 0.0
        target_lgas = (
            candidates.set_index("h3_index").loc[s_h3, "lga_name"].tolist() if s_h3 else []
        )
        sens_rows.append(
            {
                "threshold_min": int(thresh),
                "baseline_underserved_pop": round(u_base, 0),
                "newly_covered_pop_3_sites": round(captured, 0),
                "underserved_reduction_pct": round((captured / u_base * 100.0), 2) if u_base > 0 else 0.0,
                "target_lgas": " | ".join(target_lgas),
                "selected_h3_indices": ", ".join(s_h3),
            }
        )

    sens_df = pd.DataFrame(sens_rows)
    sens_out = PROCESSED_DIR / "optimization_sensitivity.csv"
    sens_df.to_csv(sens_out, index=False)
    logger.info(f"Saved threshold sensitivity table -> {sens_out}")
    logger.info("Day 5 MCLP capital allocation optimization complete.")


if __name__ == "__main__":
    main()