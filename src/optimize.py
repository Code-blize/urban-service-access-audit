from pathlib import Path
import logging
import yaml
import numpy as np
import pandas as pd
import geopandas as gpd
import pulp
from scipy.spatial.distance import cdist, pdist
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


def _build_cost_matrix(
    underserved: gpd.GeoDataFrame,
    candidates: gpd.GeoDataFrame,
    cand_od: pd.DataFrame,
    max_cutoff_min: float,
) -> np.ndarray:
    """Build dense (n_demand x n_candidates) network travel-time matrix up to max_cutoff_min."""
    demand_ids = underserved["h3_index"].tolist()
    cand_ids = candidates["h3_index"].tolist()
    demand_idx_map = {h: i for i, h in enumerate(demand_ids)}
    cand_idx_map = {h: j for j, h in enumerate(cand_ids)}

    sub_od = cand_od[
        (cand_od["demand_h3"].isin(demand_idx_map))
        & (cand_od["candidate_h3"].isin(cand_idx_map))
        & (cand_od["travel_time_min"] <= max_cutoff_min)
    ].copy()

    cost_matrix = np.full((len(demand_ids), len(cand_ids)), 9999.0, dtype=float)
    d_rows = sub_od["demand_h3"].map(demand_idx_map).to_numpy()
    c_cols = sub_od["candidate_h3"].map(cand_idx_map).to_numpy()
    cost_matrix[d_rows, c_cols] = sub_od["travel_time_min"].to_numpy(dtype=float)
    return cost_matrix


def solve_mclp_for_threshold(
    scored_hex: gpd.GeoDataFrame,
    candidates: gpd.GeoDataFrame,
    cand_od: pd.DataFrame,
    service_radius_min: float,
    p_facilities: int,
    min_spacing_m: float,
    enforce_spacing: bool = True,
) -> tuple[list[str], pd.DataFrame]:
    """
    Solve the Binary Maximal Covering Location Problem (MCLP) for a given travel-time threshold.
    """
    underserved = scored_hex[scored_hex["min_travel_time_min"] > service_radius_min].copy().reset_index(drop=True)
    if underserved.empty:
        return [], pd.DataFrame()

    cand_ids = candidates["h3_index"].tolist()
    cost_matrix = _build_cost_matrix(underserved, candidates, cand_od, max_cutoff_min=service_radius_min)
    weights = underserved["population"].to_numpy(dtype=float)

    mclp = MCLP.from_cost_matrix(
        cost_matrix=cost_matrix,
        weights=weights,
        service_radius=service_radius_min,
        p_facilities=p_facilities,
        name=f"MCLP_{int(service_radius_min)}min",
    )

    if enforce_spacing and min_spacing_m > 0:
        coords = candidates[["centroid_x", "centroid_y"]].to_numpy()
        dist_mat = cdist(coords, coords)
        close_i, close_j = np.where(
            (dist_mat < min_spacing_m) & (np.triu(np.ones_like(dist_mat, dtype=bool), k=1))
        )
        for i, j in zip(close_i, close_j):
            mclp.problem += (mclp.fac_vars[int(i)] + mclp.fac_vars[int(j)] <= 1, f"spacing_{i}_{j}")

    solver = _get_milp_solver()
    mclp.solve(solver)

    selected_indices = [
        j for j, var in enumerate(mclp.fac_vars) if pulp.value(var) is not None and pulp.value(var) > 0.5
    ]
    selected_h3 = [cand_ids[j] for j in selected_indices]

    # Order selected sites greedily by marginal newly captured population
    remaining_uncovered = np.ones(len(underserved), dtype=bool)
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


def solve_gradual_step_decay_mclp(
    scored_hex: gpd.GeoDataFrame,
    candidates: gpd.GeoDataFrame,
    cand_od: pd.DataFrame,
    decay_cfg: dict,
    primary_radius_min: float = 15.0,
    p_facilities: int = 3,
    min_spacing_m: float = 1500.0,
    enforce_spacing: bool = True,
) -> tuple[list[str], pd.DataFrame, dict]:
    """
    Solve the Multi-Bucket Step-Decay Gradual-Coverage MCLP aligning exact E2SFCA weights
    (0-10 min: 1.00, 10-15 min: 0.68, 15-20 min: 0.22) with MILP location-allocation.
    """
    underserved = scored_hex[scored_hex["min_travel_time_min"] > primary_radius_min].copy().reset_index(drop=True)
    n_demand = len(underserved)
    n_cand = len(candidates)
    cand_ids = candidates["h3_index"].tolist()

    w_0_10 = float(decay_cfg.get("0-10", 1.00))
    w_10_15 = float(decay_cfg.get("10-15", 0.68))
    w_15_20 = float(decay_cfg.get("15-20", 0.22))
    buckets = [
        (10.0, w_0_10, "0-10 min"),
        (15.0, w_10_15, "10-15 min"),
        (20.0, w_15_20, "15-20 min"),
    ]

    cost_matrix = _build_cost_matrix(underserved, candidates, cand_od, max_cutoff_min=20.0)
    weights = underserved["population"].to_numpy(dtype=float)
    base_times = underserved["min_travel_time_min"].to_numpy(dtype=float)

    # Baseline step-decay credit already held by cells in the 15-20 min band
    base_decay_w = np.where(base_times <= 20.0, w_15_20, 0.0)

    prob = pulp.LpProblem("Gradual_Step_Decay_MCLP", pulp.LpMaximize)
    y = [pulp.LpVariable(f"y_{j}", cat="Binary") for j in range(n_cand)]

    obj_terms = []
    for i in range(n_demand):
        pop_i = float(weights[i])
        b_vars_for_i = []
        for b_idx, (upper_min, w_b, _) in enumerate(buckets):
            delta_w = max(0.0, w_b - float(base_decay_w[i]))
            if delta_w <= 1e-9:
                continue
            covering_j = np.where(cost_matrix[i, :] <= upper_min)[0]
            if len(covering_j) == 0:
                continue

            z_ib = pulp.LpVariable(f"z_{i}_{b_idx}", cat="Binary")
            b_vars_for_i.append(z_ib)
            obj_terms.append(pop_i * delta_w * z_ib)
            prob += (pulp.lpSum(y[int(j)] for j in covering_j) >= z_ib, f"cov_{i}_{b_idx}")

        if len(b_vars_for_i) > 1:
            prob += (pulp.lpSum(b_vars_for_i) <= 1, f"excl_{i}")

    prob += pulp.lpSum(obj_terms), "Total_Marginal_Decay_Weighted_Population"
    prob += (pulp.lpSum(y) == p_facilities, "Facility_Budget")

    spacing_pairs_count = 0
    if enforce_spacing and min_spacing_m > 0:
        coords = candidates[["centroid_x", "centroid_y"]].to_numpy()
        dist_mat = cdist(coords, coords)
        close_i, close_j = np.where(
            (dist_mat < min_spacing_m) & (np.triu(np.ones_like(dist_mat, dtype=bool), k=1))
        )
        spacing_pairs_count = len(close_i)
        for idx_i, idx_j in zip(close_i, close_j):
            prob += (y[int(idx_i)] + y[int(idx_j)] <= 1, f"spacing_{idx_i}_{idx_j}")

    solver = _get_milp_solver()
    prob.solve(solver)

    selected_indices = [
        j for j in range(n_cand) if pulp.value(y[j]) is not None and pulp.value(y[j]) > 0.5
    ]
    selected_h3 = [cand_ids[j] for j in selected_indices]

    # Helper to compute marginal decay-weighted population gain for any subset of site indices
    def _eval_subset(sub_indices: list[int]) -> tuple[float, float, float, float, float]:
        if not sub_indices:
            return 0.0, 0.0, 0.0, 0.0, 0.0
        best_new = np.min(cost_matrix[:, sub_indices], axis=1)
        post_t = np.minimum(base_times, best_new)

        post_w = np.where(
            post_t <= 10.0,
            w_0_10,
            np.where(post_t <= 15.0, w_10_15, np.where(post_t <= 20.0, w_15_20, 0.0)),
        )
        marginal_weighted = float(np.sum(weights * np.maximum(0.0, post_w - base_decay_w)))
        pop_0_10 = float(weights[post_t <= 10.0].sum())
        pop_10_15 = float(weights[(post_t > 10.0) & (post_t <= 15.0)].sum())
        pop_15_20_new = float(weights[(post_t > 15.0) & (post_t <= 20.0) & (base_times > 20.0)].sum())
        strict_15 = pop_0_10 + pop_10_15
        return marginal_weighted, strict_15, pop_0_10, pop_10_15, pop_15_20_new

    # Order selected sites greedily by marginal decay-weighted population contribution
    ordered_indices: list[int] = []
    remaining = list(selected_indices)
    site_rows = []
    prev_weighted_gain = 0.0

    while remaining:
        best_j = None
        best_total_w = -1.0
        for cand_j in remaining:
            tot_w, _, _, _, _ = _eval_subset(ordered_indices + [cand_j])
            if tot_w > best_total_w:
                best_total_w = tot_w
                best_j = cand_j

        ordered_indices.append(best_j)
        remaining.remove(best_j)
        marginal_w_gain = best_total_w - prev_weighted_gain
        prev_weighted_gain = best_total_w

        # Individual site breakdown across buckets
        _, s_strict15, s_0_10, s_10_15, s_15_20 = _eval_subset([best_j])
        site_rows.append(
            {
                "site_rank": len(ordered_indices),
                "h3_index": cand_ids[best_j],
                "marginal_decay_weighted_pop": round(marginal_w_gain, 1),
                "standalone_strict_15min_pop": round(s_strict15, 0),
                "standalone_0_10min_pop": round(s_0_10, 0),
                "standalone_10_15min_pop": round(s_10_15, 0),
                "standalone_15_20min_partial_pop": round(s_15_20, 0),
            }
        )

    tot_w_gain, tot_strict15, tot_0_10, tot_10_15, tot_15_20_new = _eval_subset(ordered_indices)

    sel_coords = candidates.iloc[ordered_indices][["centroid_x", "centroid_y"]].to_numpy()
    pairwise_m = pdist(sel_coords) if len(ordered_indices) > 1 else np.array([np.inf])

    summary = {
        "enforce_spacing": enforce_spacing,
        "spacing_constraints_count": spacing_pairs_count,
        "min_pairwise_dist_m": round(float(np.min(pairwise_m)), 1),
        "all_pairwise_dists_m": [round(float(d), 1) for d in pairwise_m],
        "marginal_decay_weighted_pop": round(tot_w_gain, 1),
        "strict_15min_newly_covered_pop": round(tot_strict15, 0),
        "bucket_0_10min_pop": round(tot_0_10, 0),
        "bucket_10_15min_pop": round(tot_10_15, 0),
        "bucket_15_20min_partial_pop": round(tot_15_20_new, 0),
    }

    ordered_h3 = [cand_ids[j] for j in ordered_indices]
    return ordered_h3, pd.DataFrame(site_rows), summary


def evaluate_post_intervention(
    scored_hex: gpd.GeoDataFrame,
    cand_od: pd.DataFrame,
    selected_h3: list[str],
    service_radius_min: float,
) -> tuple[gpd.GeoDataFrame, pd.DataFrame]:
    """Compute updated travel times per hexagon and a before-vs.-after executive impact table."""
    updated = scored_hex.copy()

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

    tot_pop = float(updated["population"].sum())
    base_served = float(updated.loc[~updated["is_underserved_15min"], "population"].sum())
    post_served = float(updated.loc[~updated["post_is_underserved_15min"], "population"].sum())
    net_new_pop = post_served - base_served

    base_underserved = tot_pop - base_served
    post_underserved = tot_pop - post_served
    underserved_reduction_pct = (net_new_pop / base_underserved * 100.0) if base_underserved > 0 else 0.0

    u_mask = updated["is_underserved_15min"]
    base_u_time = float(np.average(updated.loc[u_mask, "min_travel_time_min"], weights=updated.loc[u_mask, "population"]))
    post_u_time = float(np.average(updated.loc[u_mask, "post_min_travel_time_min"], weights=updated.loc[u_mask, "population"]))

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
    decay_cfg = cfg["accessibility"]["decay_weights"]

    scored_hex = gpd.read_parquet(PROCESSED_DIR / "accessibility_scores.parquet")
    facilities = gpd.read_parquet(PROCESSED_DIR / "facilities_scored.parquet")
    cand_od = pd.read_parquet(INTERIM_DIR / "candidate_od_times.parquet")

    candidates = filter_candidate_sites(scored_hex, facilities, existing_buffer_m=1000.0, min_candidate_pop=50.0)

    # 1. Solve primary binary MCLP scenario (15-min service radius, p = 3)
    logger.info(f"Solving Binary MCLP optimization for p={p_budget} facilities at {primary_radius:.0f}-min threshold...")
    selected_h3, site_stats = solve_mclp_for_threshold(
        scored_hex=scored_hex,
        candidates=candidates,
        cand_od=cand_od,
        service_radius_min=primary_radius,
        p_facilities=p_budget,
        min_spacing_m=min_spacing_m,
        enforce_spacing=True,
    )

    updated_hex, impact_df = evaluate_post_intervention(
        scored_hex=scored_hex,
        cand_od=cand_od,
        selected_h3=selected_h3,
        service_radius_min=primary_radius,
    )

    sites_gdf = candidates[candidates["h3_index"].isin(selected_h3)].merge(site_stats, on="h3_index")
    sites_gdf = sites_gdf.sort_values("site_rank").reset_index(drop=True)
    sites_gdf["site_label"] = [
        f"Site {r}: {lga}" for r, lga in zip(sites_gdf["site_rank"], sites_gdf["lga_name"])
    ]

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
    sites_wgs84.to_file(PROCESSED_DIR / "optimal_sites_top3.geojson", driver="GeoJSON")
    updated_hex.to_parquet(PROCESSED_DIR / "post_intervention_scores.parquet")
    impact_df.to_csv(PROCESSED_DIR / "optimization_impact_summary.csv", index=False)

    # 2. Sensitivity Analysis across 10-, 15-, and 20-minute thresholds
    sens_rows = []
    for thresh in [10.0, 15.0, 20.0]:
        s_h3, s_stats = solve_mclp_for_threshold(
            scored_hex=scored_hex,
            candidates=candidates,
            cand_od=cand_od,
            service_radius_min=thresh,
            p_facilities=p_budget,
            min_spacing_m=min_spacing_m,
            enforce_spacing=True,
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
    pd.DataFrame(sens_rows).to_csv(PROCESSED_DIR / "optimization_sensitivity.csv", index=False)

    # 3. Multi-Bucket Step-Decay Gradual-Coverage MCLP + Spacing Binding Diagnostics
    logger.info("Solving Multi-Bucket Step-Decay Gradual-Coverage MCLP (0-10 / 10-15 / 15-20 min)...")
    grad_h3, grad_stats, grad_summary = solve_gradual_step_decay_mclp(
        scored_hex=scored_hex,
        candidates=candidates,
        cand_od=cand_od,
        decay_cfg=decay_cfg,
        primary_radius_min=primary_radius,
        p_facilities=p_budget,
        min_spacing_m=min_spacing_m,
        enforce_spacing=True,
    )

    grad_sites_gdf = candidates[candidates["h3_index"].isin(grad_h3)].merge(grad_stats, on="h3_index")
    grad_sites_gdf = grad_sites_gdf.sort_values("site_rank").reset_index(drop=True)
    grad_sites_gdf["site_label"] = [
        f"Gradual Site {r}: {lga}" for r, lga in zip(grad_sites_gdf["site_rank"], grad_sites_gdf["lga_name"])
    ]
    grad_sites_gdf.to_crs("EPSG:4326").to_file(
        PROCESSED_DIR / "gradual_mclp_sites_top3.geojson", driver="GeoJSON"
    )

    # Run unconstrained-spacing variants to test if the 1,500m spacing constraint binds
    bin_unconstrained_h3, bin_unconstrained_stats = solve_mclp_for_threshold(
        scored_hex=scored_hex,
        candidates=candidates,
        cand_od=cand_od,
        service_radius_min=primary_radius,
        p_facilities=p_budget,
        min_spacing_m=0.0,
        enforce_spacing=False,
    )
    grad_unconstrained_h3, _, grad_unconstrained_summary = solve_gradual_step_decay_mclp(
        scored_hex=scored_hex,
        candidates=candidates,
        cand_od=cand_od,
        decay_cfg=decay_cfg,
        primary_radius_min=primary_radius,
        p_facilities=p_budget,
        min_spacing_m=0.0,
        enforce_spacing=False,
    )

    cand_indexed = candidates.set_index("h3_index")

    def _min_dist_m(h3_list: list[str]) -> float:
        pts = cand_indexed.loc[h3_list, ["centroid_x", "centroid_y"]].to_numpy()
        return round(float(np.min(pdist(pts))), 1) if len(h3_list) > 1 else np.inf

    bin_constrained_lgas = " | ".join(cand_indexed.loc[selected_h3, "lga_name"].tolist())
    bin_unconstrained_lgas = " | ".join(cand_indexed.loc[bin_unconstrained_h3, "lga_name"].tolist())
    grad_constrained_lgas = " | ".join(cand_indexed.loc[grad_h3, "lga_name"].tolist())
    grad_unconstrained_lgas = " | ".join(cand_indexed.loc[grad_unconstrained_h3, "lga_name"].tolist())

    comparison_df = pd.DataFrame(
        [
            {
                "model_variant": "Binary MCLP (15-min cliff, 1.5km spacing)",
                "spacing_enforced": True,
                "target_lgas": bin_constrained_lgas,
                "selected_h3": ", ".join(selected_h3),
                "min_pairwise_dist_m": _min_dist_m(selected_h3),
                "spacing_bound": _min_dist_m(selected_h3) != _min_dist_m(bin_unconstrained_h3) or selected_h3 != bin_unconstrained_h3,
                "strict_15min_pop": float(site_stats["marginal_newly_covered_pop"].sum()),
                "bucket_15_20min_partial_pop": 0.0,
                "decay_weighted_pop_score": np.nan,
            },
            {
                "model_variant": "Binary MCLP (15-min cliff, NO spacing)",
                "spacing_enforced": False,
                "target_lgas": bin_unconstrained_lgas,
                "selected_h3": ", ".join(bin_unconstrained_h3),
                "min_pairwise_dist_m": _min_dist_m(bin_unconstrained_h3),
                "spacing_bound": False,
                "strict_15min_pop": float(bin_unconstrained_stats["marginal_newly_covered_pop"].sum()),
                "bucket_15_20min_partial_pop": 0.0,
                "decay_weighted_pop_score": np.nan,
            },
            {
                "model_variant": "Multi-Bucket Step-Decay MCLP (1.5km spacing)",
                "spacing_enforced": True,
                "target_lgas": grad_constrained_lgas,
                "selected_h3": ", ".join(grad_h3),
                "min_pairwise_dist_m": grad_summary["min_pairwise_dist_m"],
                "spacing_bound": grad_h3 != grad_unconstrained_h3,
                "strict_15min_pop": grad_summary["strict_15min_newly_covered_pop"],
                "bucket_15_20min_partial_pop": grad_summary["bucket_15_20min_partial_pop"],
                "decay_weighted_pop_score": grad_summary["marginal_decay_weighted_pop"],
            },
            {
                "model_variant": "Multi-Bucket Step-Decay MCLP (NO spacing)",
                "spacing_enforced": False,
                "target_lgas": grad_unconstrained_lgas,
                "selected_h3": ", ".join(grad_unconstrained_h3),
                "min_pairwise_dist_m": grad_unconstrained_summary["min_pairwise_dist_m"],
                "spacing_bound": False,
                "strict_15min_pop": grad_unconstrained_summary["strict_15min_newly_covered_pop"],
                "bucket_15_20min_partial_pop": grad_unconstrained_summary["bucket_15_20min_partial_pop"],
                "decay_weighted_pop_score": grad_unconstrained_summary["marginal_decay_weighted_pop"],
            },
        ]
    )
    comparison_df.to_csv(PROCESSED_DIR / "gradual_vs_binary_comparison.csv", index=False)
    logger.info("Saved Multi-Bucket vs. Binary MCLP & spacing diagnostics -> data/processed/gradual_vs_binary_comparison.csv")
    logger.info("Day 5 MCLP capital allocation optimization complete.")


if __name__ == "__main__":
    main()