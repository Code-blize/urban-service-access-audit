from pathlib import Path
import numpy as np
import geopandas as gpd
from scipy.spatial.distance import pdist

PROCESSED_DIR = Path("data/processed")


def test_mclp_returns_three_valid_sites():
    sites = gpd.read_file(PROCESSED_DIR / "optimal_sites_top3.geojson")
    assert len(sites) == 3, "MCLP solver must return exactly p=3 optimal sites."
    assert (sites["marginal_newly_covered_pop"] > 0).all()

    sites_utm = sites.to_crs("EPSG:32631")
    coords = np.column_stack([sites_utm.geometry.centroid.x, sites_utm.geometry.centroid.y])
    pairwise_dist_m = pdist(coords)
    assert np.all(pairwise_dist_m >= 1500.0), f"Spacing constraint violated: {pairwise_dist_m}"


def test_post_intervention_coverage_gain():
    post = gpd.read_parquet(PROCESSED_DIR / "post_intervention_scores.parquet")
    assert (post["post_min_travel_time_min"] <= post["min_travel_time_min"] + 1e-6).all()
    assert post["newly_covered_15min"].sum() > 0