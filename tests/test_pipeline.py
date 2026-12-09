from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
from scipy.spatial.distance import pdist

PROCESSED_DIR = Path("data/processed")


def test_accessibility_scores_integrity():
    scores = gpd.read_parquet(PROCESSED_DIR / "accessibility_scores.parquet")
    assert len(scores) > 4000
    assert scores.crs == "EPSG:32631"
    assert (scores["min_travel_time_min"] > 0).all()
    assert (scores["population"] >= 10).all()
    assert scores["vulnerability_index"].between(0, 100).all()


def test_mclp_optimal_sites_constraints():
    sites = gpd.read_file(PROCESSED_DIR / "optimal_sites_top3.geojson")
    assert len(sites) == 3, "Solver must return exactly p=3 optimal facility locations."
    assert (sites["marginal_newly_covered_pop"] > 0).all()

    # Verify minimum 1,500m spacing constraint in projected metric CRS
    sites_utm = sites.to_crs("EPSG:32631")
    coords = np.column_stack([sites_utm.geometry.centroid.x, sites_utm.geometry.centroid.y])
    pairwise_distances = pdist(coords)
    assert np.all(pairwise_distances >= 1500.0), f"Sites violated 1.5km spacing: {pairwise_distances}"


def test_post_intervention_monotonic_improvement():
    post = gpd.read_parquet(PROCESSED_DIR / "post_intervention_scores.parquet")
    assert (post["post_min_travel_time_min"] <= post["min_travel_time_min"] + 1e-6).all()
    assert post["newly_covered_15min"].sum() > 0