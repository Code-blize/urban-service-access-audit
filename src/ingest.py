from pathlib import Path
import logging
import requests
import yaml
import numpy as np
import pandas as pd
import geopandas as gpd
import osmnx as ox
import rasterio
from rasterio.mask import mask
from rasterio.warp import calculate_default_transform, reproject, Resampling

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

RAW_DIR = Path("data/raw")
INTERIM_DIR = Path("data/interim")


def load_config(path: str = "config/params.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def download_file(url: str, dest: Path) -> Path:
    """Atomically download a file via a .part temporary file and verify byte length."""
    if dest.exists() and dest.stat().st_size > 0:
        logger.info(f"Using cached file: {dest}")
        return dest

    tmp_dest = dest.with_suffix(dest.suffix + ".part")
    logger.info(f"Downloading {url} -> {dest}")
    with requests.get(url, stream=True, timeout=300) as r:
        r.raise_for_status()
        expected_size = int(r.headers.get("Content-Length", 0))
        downloaded = 0
        with open(tmp_dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)

    if expected_size and downloaded < expected_size:
        tmp_dest.unlink(missing_ok=True)
        raise IOError(
            f"Incomplete download for {dest.name}: got {downloaded:,} of {expected_size:,} bytes."
        )

    tmp_dest.replace(dest)
    return dest


def ingest_boundaries(cfg: dict) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Download ADM2 boundaries, filter to Lagos LGAs, and project to metric CRS."""
    meta = requests.get(cfg["data_sources"]["geoboundaries_api"], timeout=60).json()
    geojson_path = download_file(meta["gjDownloadURL"], RAW_DIR / "nga_adm2.geojson")

    adm2 = gpd.read_file(geojson_path)
    state_poly = ox.geocode_to_gdf(f"{cfg['study_area']['state_name']} State, Nigeria")
    state_poly = state_poly.to_crs(adm2.crs)

    adm2_proj = adm2.to_crs(cfg["study_area"]["crs_projected"])
    state_proj = state_poly.to_crs(cfg["study_area"]["crs_projected"])

    lagos_lgas = adm2_proj[adm2_proj.geometry.centroid.within(state_proj.union_all())].copy()
    lagos_lgas = lagos_lgas[["shapeName", "shapeID", "geometry"]].rename(
        columns={"shapeName": "lga_name", "shapeID": "lga_id"}
    )
    lagos_lgas = lagos_lgas.reset_index(drop=True)

    buf_m = cfg["study_area"]["network_buffer_meters"]
    buffered_state = gpd.GeoDataFrame(
        geometry=[lagos_lgas.union_all().buffer(buf_m)],
        crs=cfg["study_area"]["crs_projected"],
    )

    out_path = INTERIM_DIR / "boundaries.parquet"
    lagos_lgas.to_parquet(out_path)
    logger.info(f"Saved {len(lagos_lgas)} Lagos LGAs -> {out_path}")
    return lagos_lgas, buffered_state


def _crop_raster_to_lagos(src_path_or_url: str | Path, geoms: list[dict], dst_path: Path) -> None:
    with rasterio.open(src_path_or_url) as src:
        out_image, out_transform = mask(src, geoms, crop=True, nodata=0.0)
        out_meta = src.meta.copy()
        out_meta.update(
            {
                "driver": "GTiff",
                "height": out_image.shape[1],
                "width": out_image.shape[2],
                "transform": out_transform,
                "nodata": 0.0,
                "compress": "lzw",
            }
        )
        with rasterio.open(dst_path, "w", **out_meta) as dst:
            dst.write(out_image)


def ingest_worldpop(cfg: dict, lagos_lgas: gpd.GeoDataFrame) -> Path:
    """Crop WorldPop 100m raster to Lagos State and reproject to metric CRS."""
    url = cfg["data_sources"]["worldpop_url"]
    raw_tif = RAW_DIR / "nga_pop_2026_100m.tif"
    cropped_wgs84 = RAW_DIR / "lagos_pop_2026_wgs84.tif"
    out_tif = INTERIM_DIR / "worldpop_lagos_2026_utm31n.tif"

    lagos_wgs84 = lagos_lgas.to_crs("EPSG:4326")
    geoms = [lagos_wgs84.union_all().__geo_interface__]

    if not cropped_wgs84.exists() or cropped_wgs84.stat().st_size == 0:
        try:
            logger.info("Streaming Lagos window directly from WorldPop GeoTIFF...")
            _crop_raster_to_lagos(url, geoms, cropped_wgs84)
        except Exception as exc:
            logger.warning(f"Remote window crop failed ({exc}); falling back to full download...")
            if raw_tif.exists():
                try:
                    with rasterio.open(raw_tif):
                        pass
                except rasterio.errors.RasterioIOError:
                    logger.warning("Removing corrupted cached raster before re-downloading...")
                    raw_tif.unlink(missing_ok=True)
            download_file(url, raw_tif)
            _crop_raster_to_lagos(raw_tif, geoms, cropped_wgs84)

    dst_crs = cfg["study_area"]["crs_projected"]
    with rasterio.open(cropped_wgs84) as src:
        transform, width, height = calculate_default_transform(
            src.crs, dst_crs, src.width, src.height, *src.bounds
        )
        kwargs = src.meta.copy()
        kwargs.update({"crs": dst_crs, "transform": transform, "width": width, "height": height})

        with rasterio.open(out_tif, "w", **kwargs) as dst:
            reproject(
                source=rasterio.band(src, 1),
                destination=rasterio.band(dst, 1),
                src_transform=src.transform,
                src_crs=src.crs,
                dst_transform=transform,
                dst_crs=dst_crs,
                resampling=Resampling.bilinear,
            )

    logger.info(f"Saved clipped & projected WorldPop raster -> {out_tif}")
    return out_tif


def deduplicate_facilities(gdf: gpd.GeoDataFrame, radius_m: float) -> gpd.GeoDataFrame:
    """Keep higher-priority source (GRID3=1 > OSM=2) and merge duplicates within radius_m."""
    gdf = gdf.sort_values("source_priority").reset_index(drop=True)
    kept_indices = []
    taken_mask = np.zeros(len(gdf), dtype=bool)
    sindex = gdf.sindex

    for idx, geom in enumerate(gdf.geometry):
        if taken_mask[idx]:
            continue
        kept_indices.append(idx)
        neighbors = list(sindex.intersection(geom.buffer(radius_m).bounds))
        for n_idx in neighbors:
            if not taken_mask[n_idx] and geom.distance(gdf.geometry.iloc[n_idx]) <= radius_m:
                taken_mask[n_idx] = True

    return gdf.iloc[kept_indices].reset_index(drop=True)


def ingest_facilities(cfg: dict, lagos_lgas: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Merge GRID3 v4.0 + OSM health facilities, project to EPSG:32631, and deduplicate."""
    crs_proj = cfg["study_area"]["crs_projected"]
    state_union = lagos_lgas.union_all()

    gpkg_path = download_file(
        cfg["data_sources"]["grid3_url"], RAW_DIR / "grid3_nga_health_facility_v4.gpkg"
    )
    grid3 = gpd.read_file(gpkg_path)
    grid3 = grid3[grid3.geometry.notnull() & ~grid3.geometry.is_empty].to_crs(crs_proj)
    grid3 = grid3[grid3.geometry.within(state_union)].copy()

    name_col = next(
        (
            c
            for c in grid3.columns
            if "name" in c.lower()
            and "state" not in c.lower()
            and "lga" not in c.lower()
            and "ward" not in c.lower()
        ),
        None,
    )
    type_col = next(
        (c for c in grid3.columns if "type" in c.lower() or "category" in c.lower() or "level" in c.lower()),
        None,
    )

    grid3_clean = gpd.GeoDataFrame(
        {
            "facility_name": grid3[name_col].fillna("Unnamed GRID3 Facility") if name_col else "GRID3 Facility",
            "facility_type": grid3[type_col].fillna("primary_health_center") if type_col else "primary_health_center",
            "source": "GRID3_v4",
            "source_priority": 1,
            "geometry": grid3.geometry,
        },
        crs=crs_proj,
    )

    lagos_wgs84_poly = lagos_lgas.to_crs("EPSG:4326").union_all()
    osm_raw = ox.features_from_polygon(lagos_wgs84_poly, tags=cfg["service"]["osm_tags"])
    osm_proj = osm_raw.to_crs(crs_proj)
    osm_proj["geometry"] = osm_proj.geometry.centroid
    osm_proj = osm_proj[osm_proj.geometry.within(state_union)].copy()

    osm_clean = gpd.GeoDataFrame(
        {
            "facility_name": osm_proj.get("name", pd.Series(index=osm_proj.index)).fillna("Unnamed OSM Facility"),
            "facility_type": osm_proj.get("amenity", pd.Series(index=osm_proj.index)).fillna("clinic"),
            "source": "OSM",
            "source_priority": 2,
            "geometry": osm_proj.geometry,
        },
        crs=crs_proj,
    )

    combined = pd.concat([grid3_clean, osm_clean], ignore_index=True)
    combined = gpd.GeoDataFrame(combined, crs=crs_proj)

    deduped = deduplicate_facilities(combined, radius_m=cfg["service"]["dedup_radius_meters"])
    deduped["facility_id"] = [f"FAC_{i:04d}" for i in range(1, len(deduped) + 1)]

    deduped = gpd.sjoin(
        deduped, lagos_lgas[["lga_name", "geometry"]], how="left", predicate="within"
    ).drop(columns=["index_right"])

    out_path = INTERIM_DIR / "facilities.parquet"
    deduped.to_parquet(out_path)
    logger.info(
        f"Facilities merged: {len(grid3_clean)} GRID3 + {len(osm_clean)} OSM -> "
        f"{len(deduped)} deduplicated saved to {out_path}"
    )
    return deduped


def ingest_road_network(cfg: dict, buffered_state: gpd.GeoDataFrame) -> None:
    """Download driveable road network, keep largest strongly connected component, project & save."""
    buf_wgs84_poly = buffered_state.to_crs("EPSG:4326").union_all()
    logger.info("Fetching OSM drive network (this takes 1-3 minutes for Lagos)...")
    G = ox.graph_from_polygon(buf_wgs84_poly, network_type=cfg["network"]["mode"], simplify=True)

    G = ox.truncate.largest_component(G, strongly=True)
    G_proj = ox.project_graph(G, to_crs=cfg["study_area"]["crs_projected"])

    out_path = INTERIM_DIR / "roads.graphml"
    ox.save_graphml(G_proj, filepath=out_path)
    logger.info(
        f"Saved projected road graph ({G_proj.number_of_nodes():,} nodes, "
        f"{G_proj.number_of_edges():,} edges) -> {out_path}"
    )


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)

    cfg = load_config()
    lagos_lgas, buffered_state = ingest_boundaries(cfg)
    ingest_worldpop(cfg, lagos_lgas)
    ingest_facilities(cfg, lagos_lgas)
    ingest_road_network(cfg, buffered_state)
    logger.info("Day 1 ingestion and CRS standardization complete.")


if __name__ == "__main__":
    main()