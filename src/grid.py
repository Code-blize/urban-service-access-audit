from pathlib import Path
import logging
import yaml
import h3
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Polygon, Point
from rasterstats import zonal_stats

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

INTERIM_DIR = Path("data/interim")


def load_config(path: str = "config/params.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def generate_h3_grid(boundaries: gpd.GeoDataFrame, resolution: int, crs_proj: str) -> gpd.GeoDataFrame:
    """Tessellate the study boundary into an H3 hexagonal grid projected to crs_proj."""
    # Buffer by 500m (~1 res-8 edge) before H3 indexing so coastal/border cells are not clipped
    buffered_union_wgs84 = (
        gpd.GeoSeries([boundaries.union_all().buffer(500)], crs=crs_proj)
        .to_crs("EPSG:4326")
        .iloc[0]
    )

    polys = (
        list(buffered_union_wgs84.geoms)
        if buffered_union_wgs84.geom_type == "MultiPolygon"
        else [buffered_union_wgs84]
    )

    h3_indices: set[str] = set()
    for poly in polys:
        h3_indices.update(h3.geo_to_cells(poly.__geo_interface__, resolution))

    sorted_cells = sorted(h3_indices)
    logger.info(f"Generated {len(sorted_cells):,} raw H3 cells at resolution {resolution}")

    # Build hexagon polygons in WGS84 (swapping H3's (lat, lon) -> Shapely's (lon, lat))
    hex_polys_wgs84 = []
    centroid_lats = []
    centroid_lons = []

    for cell in sorted_cells:
        boundary_latlon = h3.cell_to_boundary(cell)
        coords_lonlat = [(lon, lat) for lat, lon in boundary_latlon]
        coords_lonlat.append(coords_lonlat[0])
        hex_polys_wgs84.append(Polygon(coords_lonlat))

        lat, lon = h3.cell_to_latlng(cell)
        centroid_lats.append(lat)
        centroid_lons.append(lon)

    hex_gdf = gpd.GeoDataFrame(
        {
            "h3_index": sorted_cells,
            "centroid_lat": centroid_lats,
            "centroid_lon": centroid_lons,
            "geometry": hex_polys_wgs84,
        },
        crs="EPSG:4326",
    ).to_crs(crs_proj)

    # Keep only hexagons that actually intersect the official state boundary
    state_union = boundaries.union_all()
    hex_gdf = hex_gdf[hex_gdf.geometry.intersects(state_union)].reset_index(drop=True)
    logger.info(f"Retained {len(hex_gdf):,} H3 hexagons intersecting Lagos State")
    return hex_gdf


def extract_population_demand(
    hex_gdf: gpd.GeoDataFrame, raster_path: Path, min_pop: float
) -> gpd.GeoDataFrame:
    """Aggregate WorldPop pixel headcounts into each H3 hexagon and drop uninhabited cells."""
    logger.info(f"Running zonal population summation over {raster_path}...")
    stats = zonal_stats(
        hex_gdf,
        str(raster_path),
        stats=["sum"],
        nodata=0.0,
        all_touched=False,
    )
    hex_gdf["population"] = [float(s["sum"] or 0.0) for s in stats]

    total_raw_pop = hex_gdf["population"].sum()
    populated = hex_gdf[hex_gdf["population"] >= min_pop].copy().reset_index(drop=True)

    # Compute exact metric area (km²), density, and metric centroid coordinates
    populated["area_km2"] = populated.geometry.area / 1_000_000.0
    populated["pop_density_km2"] = populated["population"] / populated["area_km2"]

    centroids = populated.geometry.centroid
    populated["centroid_x"] = centroids.x
    populated["centroid_y"] = centroids.y

    retained_pop = populated["population"].sum()
    pct_retained = (retained_pop / total_raw_pop * 100.0) if total_raw_pop > 0 else 0.0
    logger.info(
        f"Filtered to {len(populated):,} populated hexagons (pop >= {min_pop}): "
        f"{retained_pop:,.0f} residents ({pct_retained:.2f}% of total population retained)"
    )
    return populated


def attach_lga_metadata(
    populated_hex: gpd.GeoDataFrame, boundaries: gpd.GeoDataFrame, crs_proj: str
) -> gpd.GeoDataFrame:
    """Assign each populated hexagon to its LGA via centroid containment with nearest fallback."""
    centroid_gdf = gpd.GeoDataFrame(
        {"h3_index": populated_hex["h3_index"]},
        geometry=[Point(xy) for xy in zip(populated_hex["centroid_x"], populated_hex["centroid_y"])],
        crs=crs_proj,
    )

    joined = gpd.sjoin(
        centroid_gdf,
        boundaries[["lga_name", "lga_id", "geometry"]],
        how="left",
        predicate="within",
    ).drop(columns=["index_right"])

    # Fallback to nearest LGA for shoreline hexagons whose centroids sit just outside coastline
    missing_mask = joined["lga_name"].isna()
    if missing_mask.any():
        nearest = gpd.sjoin_nearest(
            centroid_gdf.loc[missing_mask, ["h3_index", "geometry"]],
            boundaries[["lga_name", "lga_id", "geometry"]],
            how="left",
        ).drop(columns=["index_right"])
        joined.loc[missing_mask, ["lga_name", "lga_id"]] = nearest[["lga_name", "lga_id"]].values

    # Deduplicate in case a centroid lies exactly on a shared border
    joined = joined.drop_duplicates(subset=["h3_index"])

    result = populated_hex.merge(joined[["h3_index", "lga_name", "lga_id"]], on="h3_index", how="left")
    return gpd.GeoDataFrame(result, geometry="geometry", crs=crs_proj)


def main() -> None:
    cfg = load_config()
    crs_proj = cfg["study_area"]["crs_projected"]
    res = cfg["study_area"]["h3_resolution"]
    min_pop = cfg["study_area"]["min_hex_population"]

    boundaries = gpd.read_parquet(INTERIM_DIR / "boundaries.parquet")
    raster_path = INTERIM_DIR / "worldpop_lagos_2026_utm31n.tif"

    hex_gdf = generate_h3_grid(boundaries, resolution=res, crs_proj=crs_proj)
    populated_hex = extract_population_demand(hex_gdf, raster_path=raster_path, min_pop=min_pop)
    demand_hexagons = attach_lga_metadata(populated_hex, boundaries=boundaries, crs_proj=crs_proj)

    # Order columns cleanly for downstream network routing, E2SFCA, and optimization
    cols = [
        "h3_index",
        "lga_name",
        "lga_id",
        "population",
        "area_km2",
        "pop_density_km2",
        "centroid_x",
        "centroid_y",
        "centroid_lat",
        "centroid_lon",
        "geometry",
    ]
    demand_hexagons = demand_hexagons[cols]

    out_path = INTERIM_DIR / "demand_hexagons.parquet"
    demand_hexagons.to_parquet(out_path)
    logger.info(f"Day 2 complete -> Saved {len(demand_hexagons):,} demand hexagons to {out_path}")


if __name__ == "__main__":
    main()