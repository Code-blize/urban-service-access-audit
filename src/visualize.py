from pathlib import Path
import logging
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import contextily as cx

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

INTERIM_DIR = Path("data/interim")
PROCESSED_DIR = Path("data/processed")
FIGURES_DIR = Path("reports/figures")


def _add_clean_basemap(ax: plt.Axes, crs: str = "EPSG:3857") -> None:
    """Attach CartoDB Positron basemap with graceful offline fallback."""
    try:
        cx.add_basemap(ax, crs=crs, source=cx.providers.CartoDB.Positron, attribution_size=6)
    except Exception as exc:
        logger.warning(f"Basemap tile fetch skipped ({exc}); using clean neutral canvas.")
        ax.set_facecolor("#f1f5f9")


def plot_network_vs_euclidean(
    boundaries: gpd.GeoDataFrame,
    isochrones: gpd.GeoDataFrame,
    distortion_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Figure 1: Side-by-side comparison of 15-min Network Isochrone vs. Naive Euclidean Buffer."""
    b_3857 = boundaries.to_crs("EPSG:3857")
    iso_15 = isochrones[isochrones["threshold_min"] == 15].to_crs("EPSG:3857")

    net_poly = iso_15[iso_15["catchment_type"] == "network_isochrone"]
    euc_poly = iso_15[iso_15["catchment_type"] == "euclidean_buffer"]

    row_15 = distortion_df[distortion_df["threshold_min"] == 15].iloc[0]

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2), dpi=300, sharex=True, sharey=True)
    fig.patch.set_facecolor("#ffffff")

    panels = [
        (
            axes[0],
            euc_poly,
            "#64748b",
            f"A. Naive Euclidean Buffer (4.25 km Radius)\n"
            f"Claimed Reachable Area: {row_15['euclidean_area_km2']:,.0f} km² ({row_15['euclidean_coverage_pct']:.2f}% pop)",
        ),
        (
            axes[1],
            net_poly,
            "#059669",
            f"B. True Road-Network Isochrone (15-Min Drive)\n"
            f"Actual Reachable Area: {row_15['network_area_km2']:,.0f} km² ({row_15['network_coverage_pct']:.2f}% pop)",
        ),
    ]

    for ax, layer, color, subtitle in panels:
        b_3857.boundary.plot(ax=ax, color="#334155", linewidth=0.6, alpha=0.6, zorder=2)
        layer.plot(ax=ax, color=color, alpha=0.45, edgecolor=color, linewidth=0.8, zorder=3)
        _add_clean_basemap(ax)
        ax.set_title(subtitle, fontsize=10.5, fontweight="bold", color="#0f172a", pad=10)
        ax.set_axis_off()

    fig.suptitle(
        f"Straight-Line Bias Overestimates 15-Minute Service Area by +{row_15['area_overestimation_pct']:.1f}% Across Lagos",
        fontsize=13,
        fontweight="bold",
        color="#0f172a",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0.02, 1, 0.93])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved Figure 1 -> {out_path}")


def plot_accessibility_gap_map(
    boundaries: gpd.GeoDataFrame,
    scored_hex: gpd.GeoDataFrame,
    lga_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Figure 2: Two-panel map of Service Vulnerability Index & Top Underserved LGAs."""
    b_3857 = boundaries.to_crs("EPSG:3857")
    hex_3857 = scored_hex.to_crs("EPSG:3857")

    fig, (ax_map, ax_bar) = plt.subplots(
        1, 2, figsize=(15.5, 6.4), dpi=300, gridspec_kw={"width_ratios": [1.55, 1.0]}
    )
    fig.patch.set_facecolor("#ffffff")

    # Left panel: H3 Service Vulnerability Index choropleth
    hex_3857.plot(
        column="vulnerability_index",
        cmap="YlOrRd",
        linewidth=0.08,
        edgecolor="#ffffff",
        alpha=0.85,
        legend=True,
        legend_kwds={
            "label": "Composite Service Vulnerability Index (0–100)",
            "orientation": "horizontal",
            "shrink": 0.72,
            "pad": 0.03,
        },
        ax=ax_map,
        zorder=3,
    )
    b_3857.boundary.plot(ax=ax_map, color="#1e293b", linewidth=0.7, alpha=0.75, zorder=4)
    _add_clean_basemap(ax_map)
    ax_map.set_title(
        "Spatial Distribution of Healthcare Vulnerability (4,075 H3 Cells)",
        fontsize=11,
        fontweight="bold",
        color="#0f172a",
        pad=10,
    )
    ax_map.set_axis_off()

    # Right panel: Top 8 Underserved LGAs horizontal bar chart
    top_lgas = lga_df.sort_values("underserved_pop_15min", ascending=True).tail(8)
    bars = ax_bar.barh(top_lgas["lga_name"], top_lgas["underserved_pop_15min"], color="#dc2626", height=0.62)
    ax_bar.set_xlabel("Underserved Residents (>15-Min Drive)", fontsize=9.5, color="#334155")
    ax_bar.set_title(
        "Top 8 LGAs by Underserved Population",
        fontsize=11,
        fontweight="bold",
        color="#0f172a",
        pad=10,
    )
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.spines["left"].set_color("#cbd5e1")
    ax_bar.spines["bottom"].set_color("#cbd5e1")
    ax_bar.grid(axis="x", linestyle="--", alpha=0.35, color="#94a3b8")
    ax_bar.tick_params(labelsize=9.5, colors="#1e293b")

    max_u = top_lgas["underserved_pop_15min"].max()
    ax_bar.set_xlim(0, max_u * 1.22)
    for bar in bars:
        val = bar.get_width()
        ax_bar.text(
            val + max_u * 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"{val:,.0f}",
            va="center",
            ha="left",
            fontsize=8.5,
            fontweight="bold",
            color="#0f172a",
        )

    fig.suptitle(
        "Lagos Primary Healthcare Gap Audit: 210,131 Residents Exceed a 15-Minute Drive",
        fontsize=13,
        fontweight="bold",
        color="#0f172a",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0.02, 1, 0.93])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved Figure 2 -> {out_path}")


def plot_optimal_three_sites(
    boundaries: gpd.GeoDataFrame,
    post_hex: gpd.GeoDataFrame,
    sites_gdf: gpd.GeoDataFrame,
    out_path: Path,
) -> None:
    """Figure 3: Capital Allocation Map showing Top 3 MCLP Sites & Newly Captured Catchments."""
    b_3857 = boundaries.to_crs("EPSG:3857")
    hex_3857 = post_hex.to_crs("EPSG:3857")
    sites_3857 = sites_gdf.to_crs("EPSG:3857")

    served_base = hex_3857[~hex_3857["is_underserved_15min"]]
    newly_cov = hex_3857[hex_3857["newly_covered_15min"]]
    still_under = hex_3857[hex_3857["post_is_underserved_15min"]]

    fig, ax = plt.subplots(figsize=(13.5, 7.2), dpi=300)
    fig.patch.set_facecolor("#ffffff")

    served_base.plot(ax=ax, color="#cbd5e1", alpha=0.45, linewidth=0.05, edgecolor="#ffffff", zorder=2)
    still_under.plot(ax=ax, color="#e11d48", alpha=0.72, linewidth=0.1, edgecolor="#ffffff", zorder=3)
    newly_cov.plot(ax=ax, color="#10b981", alpha=0.92, linewidth=0.25, edgecolor="#064e3b", zorder=4)
    b_3857.boundary.plot(ax=ax, color="#334155", linewidth=0.65, alpha=0.7, zorder=5)

    # Plot proposed optimal facility pins & callouts
    site_pts = sites_3857.geometry.centroid
    ax.scatter(
        site_pts.x,
        site_pts.y,
        s=220,
        c="#0284c7",
        edgecolors="#ffffff",
        linewidths=2.0,
        marker="*",
        zorder=7,
    )

    offsets = [(14, 14), (14, -22), (14, 14)]
    for idx, (row, pt) in enumerate(zip(sites_3857.itertuples(), site_pts)):
        dx, dy = offsets[idx % len(offsets)]
        ax.annotate(
            f"Site {row.site_rank}: {row.lga_name}\n(+{row.marginal_newly_covered_pop:,.0f} residents)",
            xy=(pt.x, pt.y),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=9,
            fontweight="bold",
            color="#0f172a",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#ffffff", edgecolor="#0284c7", lw=1.2, alpha=0.95),
            arrowprops=dict(arrowstyle="->", color="#0284c7", lw=1.2),
            zorder=8,
        )

    _add_clean_basemap(ax)

    legend_handles = [
        mpatches.Patch(color="#10b981", alpha=0.9, label="Newly Covered ≤15 Min (+15,905 residents)"),
        mpatches.Patch(color="#e11d48", alpha=0.75, label="Remains Underserved >15 Min (194,226 residents)"),
        mpatches.Patch(color="#cbd5e1", alpha=0.5, label="Served at Baseline ≤15 Min (13.01M residents)"),
        Line2D([0], [0], marker="*", color="w", label="MCLP Optimal Facility Site (p = 3)", markerfacecolor="#0284c7", markersize=14),
    ]
    ax.legend(handles=legend_handles, loc="lower left", frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", fontsize=9)

    ax.set_title(
        "Optimal Capital Allocation (MCLP): Top 3 Facility Sites Reduce Underserved Population by 7.6%",
        fontsize=12.5,
        fontweight="bold",
        color="#0f172a",
        pad=12,
    )
    ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved Figure 3 -> {out_path}")


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    boundaries = gpd.read_parquet(INTERIM_DIR / "boundaries.parquet")
    isochrones = gpd.read_file(INTERIM_DIR / "baseline_isochrones.geojson")
    scored_hex = gpd.read_parquet(PROCESSED_DIR / "accessibility_scores.parquet")
    post_hex = gpd.read_parquet(PROCESSED_DIR / "post_intervention_scores.parquet")
    sites_gdf = gpd.read_file(PROCESSED_DIR / "optimal_sites_top3.geojson")
    distortion_df = pd.read_csv(PROCESSED_DIR / "euclidean_vs_network_summary.csv")
    lga_df = pd.read_csv(PROCESSED_DIR / "lga_accessibility_summary.csv")

    plot_network_vs_euclidean(boundaries, isochrones, distortion_df, FIGURES_DIR / "01_network_vs_euclidean.png")
    plot_accessibility_gap_map(boundaries, scored_hex, lga_df, FIGURES_DIR / "02_accessibility_gap_map.png")
    plot_optimal_three_sites(boundaries, post_hex, sites_gdf, FIGURES_DIR / "03_optimal_3_sites_impact.png")
    logger.info("Day 7 publication figures generated successfully.")


if __name__ == "__main__":
    main()