from pathlib import Path
import logging
import yaml
import numpy as np
import pandas as pd
import geopandas as gpd

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

INTERIM_DIR = Path("data/interim")
PROCESSED_DIR = Path("data/processed")


def load_config(path: str = "config/params.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def assign_facility_capacity(facilities: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Assign relative capacity weights based on facility tier keywords in type/name metadata."""
    fac = facilities.copy()

    def _classify_tier(row: pd.Series) -> tuple[str, float]:
        text = f"{row.get('facility_type', '')} {row.get('facility_name', '')}".lower()
        if any(k in text for k in ["tertiary", "teaching", "federal medical", "specialist", "orthopaedic", "psychiatric"]):
            return "Tertiary / Specialist", 5.0
        if any(k in text for k in ["general hospital", "hospital", "medical center", "medical centre"]):
            return "Secondary / Hospital", 3.0
        if any(k in text for k in ["health post", "dispensary", "basic health", "cottage"]):
            return "Health Post / Basic", 0.6
        return "Primary Health Center / Clinic", 1.0

    classified = fac.apply(_classify_tier, axis=1)
    fac["capacity_tier"] = [c[0] for c in classified]
    fac["capacity_weight"] = [c[1] for c in classified]

    tier_counts = fac["capacity_tier"].value_counts().to_dict()
    logger.info(f"Assigned facility capacity tiers: {tier_counts}")
    return fac


def compute_decay_weights(travel_times: pd.Series, decay_cfg: dict) -> np.ndarray:
    """Apply step-decay weights configured in params.yaml (0-10, 10-15, 15-20 min)."""
    w_0_10 = float(decay_cfg.get("0-10", 1.00))
    w_10_15 = float(decay_cfg.get("10-15", 0.68))
    w_15_20 = float(decay_cfg.get("15-20", 0.22))

    t = travel_times.to_numpy(dtype=float)
    weights = np.zeros_like(t, dtype=float)
    weights[(t >= 0.0) & (t <= 10.0)] = w_0_10
    weights[(t > 10.0) & (t <= 15.0)] = w_10_15
    weights[(t > 15.0) & (t <= 20.0)] = w_15_20
    return weights


def run_e2sfca(
    demand_hex: gpd.GeoDataFrame,
    facilities: gpd.GeoDataFrame,
    od_df: pd.DataFrame,
    cfg: dict,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Compute E2SFCA accessibility scores, travel-time metrics, and Service Vulnerability Index."""
    max_min = float(cfg["accessibility"]["max_travel_minutes"])
    service_radius_min = float(cfg["optimization"]["service_radius_minutes"])
    decay_cfg = cfg["accessibility"]["decay_weights"]

    # 1. Exact nearest-facility metrics across ALL OD rows (including >30 min fallback pairs)
    od_sorted = od_df.sort_values("travel_time_min", ascending=True)
    nearest_df = (
        od_sorted.groupby("h3_index", as_index=False)
        .first()[["h3_index", "facility_id", "travel_time_min"]]
        .rename(
            columns={
                "facility_id": "nearest_facility_id",
                "travel_time_min": "min_travel_time_min",
            }
        )
    )

    # Count reachable facilities within 15-min and 20-min thresholds
    within_15 = (
        od_df[od_df["travel_time_min"] <= service_radius_min]
        .groupby("h3_index")["facility_id"]
        .nunique()
        .rename("facilities_within_15min")
    )
    within_20 = (
        od_df[od_df["travel_time_min"] <= max_min]
        .groupby("h3_index")["facility_id"]
        .nunique()
        .rename("facilities_within_20min")
    )

    # 2. Filter OD pairs to catchment threshold (max_min = 20 min) for E2SFCA
    catchment_od = od_df[od_df["travel_time_min"] <= max_min].copy()
    catchment_od["decay_weight"] = compute_decay_weights(catchment_od["travel_time_min"], decay_cfg)

    # Merge hexagon population and facility capacity onto catchment pairs
    pop_lookup = demand_hex.set_index("h3_index")["population"]
    cap_lookup = facilities.set_index("facility_id")["capacity_weight"]

    catchment_od["pop_i"] = catchment_od["h3_index"].map(pop_lookup).fillna(0.0)
    catchment_od["cap_j"] = catchment_od["facility_id"].map(cap_lookup).fillna(1.0)
    catchment_od["weighted_demand"] = catchment_od["pop_i"] * catchment_od["decay_weight"]

    # Step 1: Facility supply-to-demand ratio R_j (capacity units per 10,000 weighted residents)
    fac_demand = (
        catchment_od.groupby("facility_id", as_index=False)["weighted_demand"]
        .sum()
        .rename(columns={"weighted_demand": "catchment_weighted_pop"})
    )
    fac_scored = facilities.merge(fac_demand, on="facility_id", how="left")
    fac_scored["catchment_weighted_pop"] = fac_scored["catchment_weighted_pop"].fillna(0.0)
    fac_scored["supply_demand_ratio_per_10k"] = np.where(
        fac_scored["catchment_weighted_pop"] > 0,
        (fac_scored["capacity_weight"] / fac_scored["catchment_weighted_pop"]) * 10_000.0,
        0.0,
    )

    # Step 2: Hexagon accessibility score A_i = sum_j (R_j * W(d_ij))
    r_lookup = fac_scored.set_index("facility_id")["supply_demand_ratio_per_10k"]
    catchment_od["r_j"] = catchment_od["facility_id"].map(r_lookup).fillna(0.0)
    catchment_od["contrib_a_i"] = catchment_od["r_j"] * catchment_od["decay_weight"]

    hex_e2sfca = (
        catchment_od.groupby("h3_index")["contrib_a_i"]
        .sum()
        .rename("e2sfca_score")
    )

    # Combine all metrics onto demand_hexagons
    scored = demand_hex.merge(nearest_df, on="h3_index", how="left")
    scored = scored.merge(within_15, on="h3_index", how="left")
    scored = scored.merge(within_20, on="h3_index", how="left")
    scored = scored.merge(hex_e2sfca, on="h3_index", how="left")

    scored["facilities_within_15min"] = scored["facilities_within_15min"].fillna(0).astype(int)
    scored["facilities_within_20min"] = scored["facilities_within_20min"].fillna(0).astype(int)
    scored["e2sfca_score"] = scored["e2sfca_score"].fillna(0.0)
    scored["is_underserved_15min"] = scored["min_travel_time_min"] > service_radius_min

    # 3. Composite Service Vulnerability Index (0 to 100)
    # Combines travel-time friction (40%), capacity scarcity (35%), and population exposure (25%)
    time_pct = scored["min_travel_time_min"].rank(pct=True, method="average")
    scarcity_pct = 1.0 - scored["e2sfca_score"].rank(pct=True, method="average")
    pop_pct = scored["population"].rank(pct=True, method="average")

    scored["vulnerability_index"] = (
        100.0 * (0.40 * time_pct + 0.35 * scarcity_pct + 0.25 * pop_pct)
    ).round(2)

    scored["vulnerability_tier"] = pd.cut(
        scored["vulnerability_index"],
        bins=[-0.01, 25.0, 50.0, 75.0, 100.01],
        labels=["Low", "Moderate", "High", "Critical"],
    ).astype(str)

    return scored, fac_scored


def summarize_by_lga(scored_hex: gpd.GeoDataFrame, facilities: gpd.GeoDataFrame) -> pd.DataFrame:
    """Aggregate population-weighted accessibility and bottleneck metrics by LGA."""
    fac_counts = facilities.groupby("lga_name").size().rename("facility_count")

    rows = []
    for lga, grp in scored_hex.groupby("lga_name"):
        tot_pop = float(grp["population"].sum())
        underserved_pop = float(grp.loc[grp["is_underserved_15min"], "population"].sum())
        pct_within_15 = ((tot_pop - underserved_pop) / tot_pop * 100.0) if tot_pop > 0 else 0.0

        w_mean_time = float(np.average(grp["min_travel_time_min"], weights=grp["population"]))
        w_mean_e2sfca = float(np.average(grp["e2sfca_score"], weights=grp["population"]))
        w_mean_svi = float(np.average(grp["vulnerability_index"], weights=grp["population"]))
        critical_pop = float(grp.loc[grp["vulnerability_tier"] == "Critical", "population"].sum())

        rows.append(
            {
                "lga_name": lga,
                "hex_count": int(len(grp)),
                "total_population": round(tot_pop, 0),
                "facility_count": int(fac_counts.get(lga, 0)),
                "facilities_per_100k": round((fac_counts.get(lga, 0) / tot_pop) * 100_000.0, 2) if tot_pop > 0 else 0.0,
                "pop_within_15min_pct": round(pct_within_15, 2),
                "underserved_pop_15min": round(underserved_pop, 0),
                "pop_weighted_drive_min": round(w_mean_time, 2),
                "pop_weighted_e2sfca": round(w_mean_e2sfca, 3),
                "pop_weighted_svi": round(w_mean_svi, 2),
                "critical_vulnerability_pop": round(critical_pop, 0),
            }
        )

    summary = pd.DataFrame(rows).sort_values(
        by=["underserved_pop_15min", "pop_weighted_svi"], ascending=[False, False]
    ).reset_index(drop=True)
    return summary


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    cfg = load_config()

    demand_hex = gpd.read_parquet(INTERIM_DIR / "demand_hexagons.parquet")
    facilities = gpd.read_parquet(INTERIM_DIR / "facilities.parquet")
    od_df = pd.read_parquet(INTERIM_DIR / "od_travel_times.parquet")

    facilities_weighted = assign_facility_capacity(facilities)
    scored_hex, fac_scored = run_e2sfca(demand_hex, facilities_weighted, od_df, cfg)
    lga_summary = summarize_by_lga(scored_hex, fac_scored)

    hex_out = PROCESSED_DIR / "accessibility_scores.parquet"
    scored_hex.to_parquet(hex_out)
    logger.info(f"Saved hexagon accessibility & vulnerability scores -> {hex_out}")

    fac_out = PROCESSED_DIR / "facilities_scored.parquet"
    fac_scored.to_parquet(fac_out)
    logger.info(f"Saved capacity-scored facilities -> {fac_out}")

    lga_out = PROCESSED_DIR / "lga_accessibility_summary.csv"
    lga_summary.to_csv(lga_out, index=False)
    logger.info(f"Saved ranked LGA accessibility summary -> {lga_out}")
    logger.info("Day 4 E2SFCA modeling and bottleneck ranking complete.")


if __name__ == "__main__":
    main()