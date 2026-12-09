from pathlib import Path
import ast
import logging
import yaml
import numpy as np
import pandas as pd
import geopandas as gpd
import networkx as nx
import osmnx as ox
from shapely.geometry import Point

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

INTERIM_DIR = Path("data/interim")
PROCESSED_DIR = Path("data/processed")

UNPAVED_SURFACES = {"unpaved", "dirt", "earth", "ground", "gravel", "sand", "mud", "compacted"}
WALK_SPEED_M_PER_MIN = 5_000.0 / 60.0  # 5 km/h access/egress connector speed


def load_config(path: str = "config/params.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _parse_highway_tag(raw_tag) -> str:
    """Normalize OSM highway attribute (string or stringified list) to a single primary class."""
    if isinstance(raw_tag, list):
        tags = raw_tag
    elif isinstance(raw_tag, str) and raw_tag.startswith("["):
        try:
            parsed = ast.literal_eval(raw_tag)
            tags = parsed if isinstance(parsed, list) else [str(parsed)]
        except (ValueError, SyntaxError):
            tags = [raw_tag]
    else:
        tags = [str(raw_tag)] if raw_tag is not None else ["unclassified"]

    # Strip '_link' suffixes (e.g., primary_link -> primary)
    cleaned = [t.replace("_link", "") for t in tags]
    return cleaned[0] if cleaned else "unclassified"


def build_friction_graph(graph_path: Path, cfg: dict) -> tuple[nx.MultiDiGraph, float]:
    """Load projected road graph and assign realistic speed (kph) and travel_time_min to all edges."""
    logger.info(f"Loading projected road graph from {graph_path}...")
    G = ox.load_graphml(graph_path)

    speed_map: dict[str, float] = cfg["network"]["default_speeds_kph"]
    fallback_speed = float(speed_map.get("unclassified", 12.0))

    weighted_speed_sum = 0.0
    total_length_m = 0.0

    for u, v, k, data in G.edges(keys=True, data=True):
        hw_class = _parse_highway_tag(data.get("highway"))
        speed_kph = float(speed_map.get(hw_class, fallback_speed))

        # Apply 30% friction penalty on unpaved peri-urban surfaces
        surface = str(data.get("surface", "")).lower()
        if any(s in surface for s in UNPAVED_SURFACES):
            speed_kph *= 0.70

        speed_kph = max(speed_kph, 5.0)
        length_m = float(data.get("length", 10.0))
        speed_m_per_min = (speed_kph * 1000.0) / 60.0
        travel_time_min = length_m / speed_m_per_min

        data["speed_kph"] = speed_kph
        data["travel_time_min"] = travel_time_min

        weighted_speed_sum += speed_kph * length_m
        total_length_m += length_m

    mean_network_speed_kph = (weighted_speed_sum / total_length_m) if total_length_m > 0 else 25.0
    logger.info(
        f"Assigned friction weights across {G.number_of_edges():,} edges "
        f"(length-weighted mean speed: {mean_network_speed_kph:.2f} km/h)"
    )
    return G, mean_network_speed_kph


def snap_points_to_graph(
    G: nx.MultiDiGraph, x_coords: np.ndarray, y_coords: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Snap metric coordinates to nearest road nodes and return (node_ids, connector_time_min)."""
    nearest_nodes, dist_m = ox.nearest_nodes(G, X=x_coords, Y=y_coords, return_dist=True)
    nearest_nodes = np.asarray(nearest_nodes)
    dist_m = np.asarray(dist_m, dtype=float)
    connector_min = dist_m / WALK_SPEED_M_PER_MIN
    return nearest_nodes, connector_min


def compute_od_matrices(
    G: nx.MultiDiGraph,
    demand_hex: gpd.GeoDataFrame,
    facilities: gpd.GeoDataFrame,
    max_cutoff_min: float = 30.0,
    candidate_cutoff_min: float = 20.0,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[int, float]]:
    """
    Compute shortest-path travel times from H3 demand centroids to:
      1. Existing healthcare facilities (up to max_cutoff_min, plus exact nearest fallback)
      2. Candidate H3 centroids (up to candidate_cutoff_min for Day 5 MCLP optimization)
    """
    # Convert MultiDiGraph to simple DiGraph keeping minimum travel_time_min per directed edge
    logger.info("Condensing MultiDiGraph to fastest directed edge weights for Dijkstra routing...")
    G_fast = nx.DiGraph()
    for u, v, data in G.edges(data=True):
        t = data["travel_time_min"]
        if not G_fast.has_edge(u, v) or t < G_fast[u][v]["travel_time_min"]:
            G_fast.add_edge(u, v, travel_time_min=t)

    # Reverse graph allows running 1 Dijkstra per destination (facility/candidate) -> all origins
    G_rev = G_fast.reverse(copy=False)

    # Snap demand centroids and facilities
    hex_nodes, hex_conn_min = snap_points_to_graph(
        G, demand_hex["centroid_x"].to_numpy(), demand_hex["centroid_y"].to_numpy()
    )
    demand_hex["nearest_node"] = hex_nodes
    demand_hex["access_connector_min"] = hex_conn_min

    fac_x = facilities.geometry.x.to_numpy()
    fac_y = facilities.geometry.y.to_numpy()
    fac_nodes, fac_conn_min = snap_points_to_graph(G, fac_x, fac_y)
    facilities["nearest_node"] = fac_nodes
    facilities["egress_connector_min"] = fac_conn_min

    # Map road_node -> list of (h3_index, access_connector_min)
    node_to_origins: dict[int, list[tuple[str, float]]] = {}
    for h3_idx, node_id, conn_t in zip(
        demand_hex["h3_index"], demand_hex["nearest_node"], demand_hex["access_connector_min"]
    ):
        node_to_origins.setdefault(int(node_id), []).append((h3_idx, float(conn_t)))

    # Map road_node -> list of (facility_id, egress_connector_min)
    node_to_facs: dict[int, list[tuple[str, float]]] = {}
    for fac_id, node_id, conn_t in zip(
        facilities["facility_id"], facilities["nearest_node"], facilities["egress_connector_min"]
    ):
        node_to_facs.setdefault(int(node_id), []).append((fac_id, float(conn_t)))

    unique_fac_nodes = list(node_to_facs.keys())
    logger.info(
        f"Running reverse Dijkstra from {len(unique_fac_nodes):,} unique facility nodes "
        f"(cutoff={max_cutoff_min} min)..."
    )

    od_records = []
    for f_node in unique_fac_nodes:
        lengths = nx.single_source_dijkstra_path_length(
            G_rev, source=f_node, cutoff=max_cutoff_min, weight="travel_time_min"
        )
        fac_list = node_to_facs[f_node]
        for o_node, net_time in lengths.items():
            if o_node in node_to_origins:
                for h3_idx, acc_t in node_to_origins[o_node]:
                    for fac_id, egr_t in fac_list:
                        total_t = net_time + acc_t + egr_t
                        if total_t <= max_cutoff_min:
                            od_records.append((h3_idx, fac_id, round(total_t, 3)))

    od_df = pd.DataFrame(od_records, columns=["h3_index", "facility_id", "travel_time_min"])
    logger.info(f"Generated {len(od_df):,} origin-facility pairs within {max_cutoff_min} minutes")

    # Multi-source Dijkstra from ALL facility nodes simultaneously -> exact minimum drive time to every node
    min_road_time_to_fac = nx.multi_source_dijkstra_path_length(
        G_rev, sources=unique_fac_nodes, weight="travel_time_min"
    )

    # Ensure even isolated/remote hexagons >30 min away have their exact nearest facility time recorded
    covered_h3 = set(od_df["h3_index"].unique())
    missing_hex = demand_hex[~demand_hex["h3_index"].isin(covered_h3)]
    if not missing_hex.empty:
        logger.info(f"Computing exact nearest-facility fallback for {len(missing_hex)} remote hexagons...")
        fac_node_array = facilities["nearest_node"].to_numpy()
        fac_id_array = facilities["facility_id"].to_numpy()
        fac_egr_array = facilities["egress_connector_min"].to_numpy()
        fallback_rows = []

        for row in missing_hex.itertuples():
            dists = nx.single_source_dijkstra_path_length(
                G_fast, source=int(row.nearest_node), weight="travel_time_min"
            )
            best_t = np.inf
            best_fac = None
            for f_id, f_node, f_egr in zip(fac_id_array, fac_node_array, fac_egr_array):
                if int(f_node) in dists:
                    cand_t = dists[int(f_node)] + float(row.access_connector_min) + float(f_egr)
                    if cand_t < best_t:
                        best_t = cand_t
                        best_fac = f_id
            if best_fac is not None:
                fallback_rows.append((row.h3_index, best_fac, round(best_t, 3)))

        if fallback_rows:
            od_df = pd.concat(
                [od_df, pd.DataFrame(fallback_rows, columns=["h3_index", "facility_id", "travel_time_min"])],
                ignore_index=True,
            )

    # Precompute candidate-to-demand OD matrix (within candidate_cutoff_min) for Day 5 MCLP solver
    unique_cand_nodes = list(node_to_origins.keys())
    logger.info(
        f"Precomputing candidate-to-demand travel times across {len(unique_cand_nodes):,} nodes "
        f"(cutoff={candidate_cutoff_min} min)..."
    )
    cand_records = []
    for c_node in unique_cand_nodes:
        lengths = nx.single_source_dijkstra_path_length(
            G_rev, source=c_node, cutoff=candidate_cutoff_min, weight="travel_time_min"
        )
        cand_list = node_to_origins[c_node]
        for o_node, net_time in lengths.items():
            if o_node in node_to_origins:
                for orig_h3, acc_t in node_to_origins[o_node]:
                    for cand_h3, egr_t in cand_list:
                        total_t = net_time + acc_t + egr_t
                        if total_t <= candidate_cutoff_min:
                            cand_records.append((orig_h3, cand_h3, round(total_t, 3)))

    cand_od_df = pd.DataFrame(
        cand_records, columns=["demand_h3", "candidate_h3", "travel_time_min"]
    )
    logger.info(f"Saved {len(cand_od_df):,} candidate-demand pairs within {candidate_cutoff_min} min")

    return od_df, cand_od_df, min_road_time_to_fac


def build_isochrones_and_distortion(
    G: nx.MultiDiGraph,
    min_road_time_to_fac: dict[int, float],
    facilities: gpd.GeoDataFrame,
    demand_hex: gpd.GeoDataFrame,
    boundaries: gpd.GeoDataFrame,
    mean_speed_kph: float,
    crs_proj: str,
) -> tuple[gpd.GeoDataFrame, pd.DataFrame]:
    """
    Generate 10-, 15-, 20-, and 30-minute network isochrones vs. equivalent Euclidean buffers,
    and quantify straight-line area and population overestimation.
    """
    thresholds = [10, 15, 20, 30]
    state_union = boundaries.union_all()
    total_pop = float(demand_hex["population"].sum())
    mean_speed_m_per_min = (mean_speed_kph * 1000.0) / 60.0

    # Extract edge geometries with minimum travel time to nearest facility
    edge_records = []
    for u, v, k, data in G.edges(keys=True, data=True):
        t_u = min_road_time_to_fac.get(u, np.inf)
        t_v = min_road_time_to_fac.get(v, np.inf)
        edge_t = min(t_u, t_v) + (data["travel_time_min"] * 0.5)
        if edge_t <= 30.0 and "geometry" in data:
            edge_records.append((edge_t, data["geometry"]))
        elif edge_t <= 30.0:
            p_u = Point(G.nodes[u]["x"], G.nodes[u]["y"])
            p_v = Point(G.nodes[v]["x"], G.nodes[v]["y"])
            from shapely.geometry import LineString
            edge_records.append((edge_t, LineString([p_u, p_v])))

    edges_gdf = gpd.GeoDataFrame(edge_records, columns=["min_time", "geometry"], crs=crs_proj)

    iso_rows = []
    summary_rows = []

    for mins in thresholds:
        # 1. Network Isochrone: 250m walkable catchment envelope around all roads reachable within `mins`
        sub_edges = edges_gdf[edges_gdf["min_time"] <= mins]
        net_poly = sub_edges.geometry.buffer(250).union_all().intersection(state_union)
        net_area_km2 = net_poly.area / 1_000_000.0
        net_pop = float(demand_hex[demand_hex.geometry.centroid.within(net_poly)]["population"].sum())
        net_pop_pct = (net_pop / total_pop) * 100.0

        # 2. Naive Euclidean Buffer: straight-line radius = mean_speed * mins
        radius_m = mean_speed_m_per_min * mins
        euc_poly = facilities.geometry.buffer(radius_m).union_all().intersection(state_union)
        euc_area_km2 = euc_poly.area / 1_000_000.0
        euc_pop = float(demand_hex[demand_hex.geometry.centroid.within(euc_poly)]["population"].sum())
        euc_pop_pct = (euc_pop / total_pop) * 100.0

        area_overest_pct = ((euc_area_km2 - net_area_km2) / net_area_km2 * 100.0) if net_area_km2 > 0 else 0.0
        pop_overest_pct = ((euc_pop - net_pop) / net_pop * 100.0) if net_pop > 0 else 0.0

        iso_rows.append(
            {
                "threshold_min": mins,
                "catchment_type": "network_isochrone",
                "area_km2": round(net_area_km2, 2),
                "covered_population": round(net_pop, 0),
                "covered_pop_pct": round(net_pop_pct, 2),
                "geometry": net_poly,
            }
        )
        iso_rows.append(
            {
                "threshold_min": mins,
                "catchment_type": "euclidean_buffer",
                "area_km2": round(euc_area_km2, 2),
                "covered_population": round(euc_pop, 0),
                "covered_pop_pct": round(euc_pop_pct, 2),
                "geometry": euc_poly,
            }
        )

        summary_rows.append(
            {
                "threshold_min": mins,
                "euclidean_radius_km": round(radius_m / 1000.0, 2),
                "network_area_km2": round(net_area_km2, 2),
                "euclidean_area_km2": round(euc_area_km2, 2),
                "area_overestimation_pct": round(area_overest_pct, 2),
                "network_covered_pop": round(net_pop, 0),
                "euclidean_covered_pop": round(euc_pop, 0),
                "network_coverage_pct": round(net_pop_pct, 2),
                "euclidean_coverage_pct": round(euc_pop_pct, 2),
                "pop_overestimation_pct": round(pop_overest_pct, 2),
            }
        )

    iso_gdf = gpd.GeoDataFrame(iso_rows, crs=crs_proj).to_crs("EPSG:4326")
    summary_df = pd.DataFrame(summary_rows)
    return iso_gdf, summary_df


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    crs_proj = cfg["study_area"]["crs_projected"]

    boundaries = gpd.read_parquet(INTERIM_DIR / "boundaries.parquet")
    demand_hex = gpd.read_parquet(INTERIM_DIR / "demand_hexagons.parquet")
    facilities = gpd.read_parquet(INTERIM_DIR / "facilities.parquet")

    G, mean_speed_kph = build_friction_graph(INTERIM_DIR / "roads.graphml", cfg)

    od_df, cand_od_df, min_road_time_to_fac = compute_od_matrices(
        G=G,
        demand_hex=demand_hex,
        facilities=facilities,
        max_cutoff_min=30.0,
        candidate_cutoff_min=float(cfg["accessibility"]["max_travel_minutes"]),
    )

    od_path = INTERIM_DIR / "od_travel_times.parquet"
    od_df.to_parquet(od_path, index=False)
    logger.info(f"Saved OD travel-time matrix -> {od_path}")

    cand_od_path = INTERIM_DIR / "candidate_od_times.parquet"
    cand_od_df.to_parquet(cand_od_path, index=False)
    logger.info(f"Saved candidate OD travel-time matrix -> {cand_od_path}")

    # Persist snapped node IDs back onto demand_hexagons and facilities
    demand_hex.to_parquet(INTERIM_DIR / "demand_hexagons.parquet")
    facilities.to_parquet(INTERIM_DIR / "facilities.parquet")

    iso_gdf, distortion_df = build_isochrones_and_distortion(
        G=G,
        min_road_time_to_fac=min_road_time_to_fac,
        facilities=facilities,
        demand_hex=demand_hex,
        boundaries=boundaries,
        mean_speed_kph=mean_speed_kph,
        crs_proj=crs_proj,
    )

    iso_path = INTERIM_DIR / "baseline_isochrones.geojson"
    iso_gdf.to_file(iso_path, driver="GeoJSON")
    logger.info(f"Saved 10/15/20/30-min network & Euclidean catchments -> {iso_path}")

    distortion_path = PROCESSED_DIR / "euclidean_vs_network_summary.csv"
    distortion_df.to_csv(distortion_path, index=False)
    logger.info(f"Saved straight-line distortion summary -> {distortion_path}")
    logger.info("Day 3 road friction modeling and OD routing complete.")


if __name__ == "__main__":
    main()