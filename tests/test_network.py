from pathlib import Path
import pandas as pd
import geopandas as gpd

INTERIM_DIR = Path("data/interim")
PROCESSED_DIR = Path("data/processed")


def test_network_travel_times_and_snapping():
    scores = gpd.read_parquet(PROCESSED_DIR / "accessibility_scores.parquet")
    assert len(scores) > 4000
    assert scores.crs == "EPSG:32631"
    assert (scores["min_travel_time_min"] > 0).all(), "Travel times must be strictly positive."
    assert scores["min_travel_time_min"].isna().sum() == 0

    # Verify interim OD matrix & snapped graph nodes when running locally
    od_path = INTERIM_DIR / "od_travel_times.parquet"
    if od_path.exists():
        od = pd.read_parquet(od_path)
        assert (od["travel_time_min"] > 0).all()
        assert "nearest_node" in scores.columns
        assert scores["nearest_node"].notna().all()


def test_euclidean_vs_network_distortion():
    summary = pd.read_csv(PROCESSED_DIR / "euclidean_vs_network_summary.csv")
    assert len(summary) == 4
    assert (summary["euclidean_area_km2"] > summary["network_area_km2"]).all()