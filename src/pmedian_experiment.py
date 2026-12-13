from pathlib import Path
import sys

# Ensure project root is on sys.path even when run directly via VS Code's Play button
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import logging
import numpy as np
import pandas as pd
import geopandas as gpd
import networkx as nx
import pulp
from scipy.spatial.distance import cdist, pdist

from src.network import load_config, build_friction_graph, snap_points_to_graph
from src.optimize import filter_candidate_sites, _get_milp_solver

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

INTERIM_DIR = Path("data/interim")
PROCESSED_DIR = Path("data/processed")


def compute_underserved_to_candidate_times(
    G: nx.MultiDiGraph,
    underserved: gpd.GeoDataFrame,
    candidates: gpd.GeoDataFrame,
) -> np.ndarray:
    """
    Compute exact network drive times (in minutes, with no 20-min cutoff) from every
    underserved demand hexagon to every feasible candidate hexagon.
    """
    G_fast = nx.DiGraph()
    for u, v, data in G.edges(data=True):
        t = data["travel_time_min"]
        if not G_fast.has_edge(u, v) or t < G_fast[u][v]["travel_time_min"]:
            G_fast.add_edge(u, v, travel_time_min=t)

    cand_nodes, cand_egr_min = snap_points_to_graph(
        G, candidates["centroid_x"].to_numpy(), candidates["centroid_y"].to_numpy()
    )

    n_demand = len(underserved)
    n_cand = len(candidates)
    cost_matrix = np.full((n_demand, n_cand), np.inf, dtype=float)

    u_nodes = underserved["nearest_node"].to_numpy(dtype=int)
    u_acc = underserved["access_connector_min"].to_numpy(dtype=float)

    logger.info(f"Running forward Dijkstra from {n_demand} underserved hexagons to {n_cand} candidates...")
    for i in range(n_demand):
        lengths = nx.single_source_dijkstra_path_length(
            G_fast, source=int(u_nodes[i]), weight="travel_time_min"
        )
        road_t = np.array([lengths.get(int(cn), np.inf) for cn in cand_nodes], dtype=float)
        cost_matrix[i, :] = road_t + u_acc[i] + cand_egr_min

    return cost_matrix


def solve_underserved_pmedian(
    underserved: gpd.GeoDataFrame,
    candidates: gpd.GeoDataFrame,
    cost_matrix: np.ndarray,
    p_facilities: int = 3,
    min_spacing_m: float = 1500.0,
    enforce_spacing: bool = True,
) -> tuple[list[str], dict]:
    """
    Solve exact MILP P-Median minimizing post-intervention population-weighted drive time
    across the underserved (>15-min) cohort.
    """
    n_demand, n_cand = cost_matrix.shape
    cand_ids = candidates["h3_index"].tolist()
    weights = underserved["population"].to_numpy(dtype=float)
    base_times = underserved["min_travel_time_min"].to_numpy(dtype=float)

    prob = pulp.LpProblem("Underserved_Cohort_PMedian", pulp.LpMinimize)
    y = [pulp.LpVariable(f"y_{j}", cat="Binary") for j in range(n_cand)]

    obj_terms = []
    for i in range(n_demand):
        pop_i = float(weights[i])
        t_base = float(base_times[i])

        # Only consider candidates that strictly improve travel time over existing facilities
        improving_j = np.where(cost_matrix[i, :] < t_base - 1e-6)[0]
        x_base = pulp.LpVariable(f"x_{i}_base", cat="Binary")
        obj_terms.append(pop_i * t_base * x_base)

        x_vars = [x_base]
        for j in improving_j:
            x_ij = pulp.LpVariable(f"x_{i}_{int(j)}", cat="Binary")
            x_vars.append(x_ij)
            obj_terms.append(pop_i * float(cost_matrix[i, int(j)]) * x_ij)
            prob += (x_ij <= y[int(j)], f"open_{i}_{int(j)}")

        prob += (pulp.lpSum(x_vars) == 1, f"assign_{i}")

    prob += pulp.lpSum(obj_terms), "Total_Underserved_Person_Minutes"
    prob += (pulp.lpSum(y) == p_facilities, "Facility_Budget")

    if enforce_spacing and min_spacing_m > 0:
        coords = candidates[["centroid_x", "centroid_y"]].to_numpy()
        dist_mat = cdist(coords, coords)
        close_i, close_j = np.where(
            (dist_mat < min_spacing_m) & (np.triu(np.ones_like(dist_mat, dtype=bool), k=1))
        )
        for idx_i, idx_j in zip(close_i, close_j):
            prob += (y[int(idx_i)] + y[int(idx_j)] <= 1, f"spacing_{idx_i}_{idx_j}")

    solver = _get_milp_solver()
    prob.solve(solver)

    selected_indices = [
        j for j in range(n_cand) if pulp.value(y[j]) is not None and pulp.value(y[j]) > 0.5
    ]

    # Rank selected sites greedily by marginal person-minutes saved
    ordered_indices: list[int] = []
    remaining = list(selected_indices)
    while remaining:
        best_j = None
        best_saved = -1.0
        for cand_j in remaining:
            sub = ordered_indices + [cand_j]
            post_t = np.minimum(base_times, np.min(cost_matrix[:, sub], axis=1))
            saved = float(np.sum(weights * (base_times - post_t)))
            if saved > best_saved:
                best_saved = saved
                best_j = cand_j
        ordered_indices.append(best_j)
        remaining.remove(best_j)

    post_t_final = np.minimum(base_times, np.min(cost_matrix[:, ordered_indices], axis=1))
    base_mean_u = float(np.average(base_times, weights=weights))
    post_mean_u = float(np.average(post_t_final, weights=weights))
    strict_15_pop = float(weights[post_t_final <= 15.0].sum())

    sel_coords = candidates.iloc[ordered_indices][["centroid_x", "centroid_y"]].to_numpy()
    min_dist_m = round(float(np.min(pdist(sel_coords))), 1)

    selected_h3 = [cand_ids[j] for j in ordered_indices]
    summary = {
        "selected_h3": selected_h3,
        "min_pairwise_dist_m": min_dist_m,
        "strict_15min_pop": round(strict_15_pop, 0),
        "base_underserved_mean_min": round(base_mean_u, 2),
        "post_underserved_mean_min": round(post_mean_u, 2),
        "mean_drive_reduction_min": round(base_mean_u - post_mean_u, 2),
        "person_minutes_saved": round(float(np.sum(weights * (base_times - post_t_final))), 0),
    }
    return selected_h3, summary


def main() -> None:
    cfg = load_config()
    scored_hex = gpd.read_parquet(PROCESSED_DIR / "accessibility_scores.parquet")
    facilities = gpd.read_parquet(PROCESSED_DIR / "facilities_scored.parquet")
    G, _ = build_friction_graph(INTERIM_DIR / "roads.graphml", cfg)

    candidates = filter_candidate_sites(scored_hex, facilities, existing_buffer_m=1000.0, min_candidate_pop=50.0)
    underserved = scored_hex[scored_hex["min_travel_time_min"] > 15.0].copy().reset_index(drop=True)

    cost_matrix = compute_underserved_to_candidate_times(G, underserved, candidates)

    h3_spaced, sum_spaced = solve_underserved_pmedian(
        underserved, candidates, cost_matrix, p_facilities=3, min_spacing_m=1500.0, enforce_spacing=True
    )
    h3_unspaced, sum_unspaced = solve_underserved_pmedian(
        underserved, candidates, cost_matrix, p_facilities=3, min_spacing_m=0.0, enforce_spacing=False
    )

    cand_lga = candidates.set_index("h3_index")["lga_name"]
    lgas_spaced = " | ".join(cand_lga.loc[h3_spaced].tolist())
    lgas_unspaced = " | ".join(cand_lga.loc[h3_unspaced].tolist())

    out_df = pd.DataFrame(
        [
            {
                "variant": "Underserved P-Median (1.5km spacing)",
                "target_lgas": lgas_spaced,
                "selected_h3": ", ".join(h3_spaced),
                "min_pairwise_dist_m": sum_spaced["min_pairwise_dist_m"],
                "spacing_bound": h3_spaced != h3_unspaced,
                "strict_15min_pop": sum_spaced["strict_15min_pop"],
                "post_underserved_mean_min": sum_spaced["post_underserved_mean_min"],
                "mean_drive_reduction_min": sum_spaced["mean_drive_reduction_min"],
            },
            {
                "variant": "Underserved P-Median (NO spacing)",
                "target_lgas": lgas_unspaced,
                "selected_h3": ", ".join(h3_unspaced),
                "min_pairwise_dist_m": sum_unspaced["min_pairwise_dist_m"],
                "spacing_bound": False,
                "strict_15min_pop": sum_unspaced["strict_15min_pop"],
                "post_underserved_mean_min": sum_unspaced["post_underserved_mean_min"],
                "mean_drive_reduction_min": sum_unspaced["mean_drive_reduction_min"],
            },
        ]
    )
    out_path = PROCESSED_DIR / "pmedian_comparison.csv"
    out_df.to_csv(out_path, index=False)
    print("\n=== UNDERSERVED-COHORT P-MEDIAN DIAGNOSTICS ===")
    print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()