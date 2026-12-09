import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st


def render_kpi_card(label: str, value: str, delta: str = "", warn: bool = False) -> None:
    delta_cls = "kpi-delta-warn" if warn else "kpi-delta"
    delta_html = f'<div class="{delta_cls}">{delta}</div>' if delta else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {delta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def simulate_capital_scenario(
    hex_df: pd.DataFrame, active_ranks: list[int], threshold_min: float = 15.0
) -> tuple[pd.DataFrame, dict]:
    """
    Vectorized real-time simulation evaluating any subset of the 3 MCLP optimal sites.
    """
    sim = hex_df.copy()
    tot_pop = float(sim["population"].sum())
    base_underserved_mask = sim["min_travel_time_min"] > threshold_min
    base_served_pop = float(sim.loc[~base_underserved_mask, "population"].sum())
    base_underserved_pop = tot_pop - base_served_pop

    if active_ranks:
        site_cols = [f"time_to_site_{r}_min" for r in active_ranks]
        best_new_time = sim[site_cols].min(axis=1)
        sim["sim_drive_time_min"] = np.minimum(sim["min_travel_time_min"], best_new_time)
    else:
        sim["sim_drive_time_min"] = sim["min_travel_time_min"]

    sim["sim_time_saved_min"] = (sim["min_travel_time_min"] - sim["sim_drive_time_min"]).clip(lower=0.0)
    sim["sim_is_underserved"] = sim["sim_drive_time_min"] > threshold_min
    sim["sim_newly_covered"] = base_underserved_mask & (~sim["sim_is_underserved"])

    post_served_pop = float(sim.loc[~sim["sim_is_underserved"], "population"].sum())
    post_underserved_pop = tot_pop - post_served_pop
    net_new_pop = post_served_pop - base_served_pop
    reduction_pct = (net_new_pop / base_underserved_pop * 100.0) if base_underserved_pop > 0 else 0.0

    if base_underserved_mask.any():
        base_u_time = float(
            np.average(sim.loc[base_underserved_mask, "min_travel_time_min"], weights=sim.loc[base_underserved_mask, "population"])
        )
        post_u_time = float(
            np.average(sim.loc[base_underserved_mask, "sim_drive_time_min"], weights=sim.loc[base_underserved_mask, "population"])
        )
    else:
        base_u_time = post_u_time = 0.0

    stats = {
        "tot_pop": tot_pop,
        "base_served_pop": base_served_pop,
        "post_served_pop": post_served_pop,
        "post_coverage_pct": (post_served_pop / tot_pop * 100.0) if tot_pop > 0 else 0.0,
        "base_underserved_pop": base_underserved_pop,
        "post_underserved_pop": post_underserved_pop,
        "net_new_pop": net_new_pop,
        "reduction_pct": reduction_pct,
        "base_u_time": base_u_time,
        "post_u_time": post_u_time,
        "time_drop_min": base_u_time - post_u_time,
        "newly_covered_hexes": int(sim["sim_newly_covered"].sum()),
    }
    return sim, stats


def plot_lga_bottlenecks(lga_df: pd.DataFrame, top_n: int = 10) -> plt.Figure:
    """Clean 2D horizontal bar chart of top LGAs ranked by underserved population (>15 min)."""
    top = lga_df.sort_values("underserved_pop_15min", ascending=True).tail(top_n)

    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")

    bars = ax.barh(top["lga_name"], top["underserved_pop_15min"], color="#f97316", height=0.62)
    ax.set_xlabel("Underserved Residents (>15-Min Drive)", color="#cbd5e1", fontsize=9.5)
    ax.set_title(f"Top {top_n} LGAs by Underserved Population", color="#f8fafc", fontsize=11, fontweight="bold", pad=10)
    ax.tick_params(colors="#cbd5e1", labelsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#334155")
    ax.spines["bottom"].set_color("#334155")
    ax.grid(axis="x", linestyle="--", alpha=0.2, color="#94a3b8")

    max_val = top["underserved_pop_15min"].max()
    ax.set_xlim(0, max_val * 1.18 if max_val > 0 else 10)

    for bar in bars:
        w = bar.get_width()
        ax.text(
            w + (max_val * 0.015),
            bar.get_y() + bar.get_height() / 2,
            f"{w:,.0f}",
            va="center",
            ha="left",
            color="#f8fafc",
            fontsize=8.5,
            fontweight="bold",
        )

    fig.tight_layout()
    return fig


def plot_distortion_comparison(distortion_df: pd.DataFrame) -> plt.Figure:
    """2D grouped bar chart contrasting Network Isochrone Area vs. Naive Euclidean Buffer Area."""
    fig, ax = plt.subplots(figsize=(7.5, 4.0), dpi=150)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")

    x = np.arange(len(distortion_df))
    width = 0.36

    b1 = ax.bar(x - width / 2, distortion_df["network_area_km2"], width, label="Real Network Isochrone (km²)", color="#10b981")
    b2 = ax.bar(x + width / 2, distortion_df["euclidean_area_km2"], width, label="Straight-Line Buffer (km²)", color="#64748b")

    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(m)} min" for m in distortion_df["threshold_min"]], color="#cbd5e1", fontsize=9.5)
    ax.set_ylabel("Reachable Service Area (km²)", color="#cbd5e1", fontsize=9.5)
    ax.set_title("Straight-Line Bias: Network vs. Euclidean Service Area", color="#f8fafc", fontsize=11, fontweight="bold", pad=10)
    ax.tick_params(colors="#cbd5e1", labelsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#334155")
    ax.spines["bottom"].set_color("#334155")
    ax.grid(axis="y", linestyle="--", alpha=0.2, color="#94a3b8")
    ax.legend(frameon=False, labelcolor="#f8fafc", fontsize=8.5, loc="upper left")

    max_y = distortion_df["euclidean_area_km2"].max()
    ax.set_ylim(0, max_y * 1.18)

    for bar, pct in zip(b2, distortion_df["area_overestimation_pct"]):
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + (max_y * 0.02),
            f"+{pct:.0f}%",
            ha="center",
            va="bottom",
            color="#fbbf24",
            fontsize=8,
            fontweight="bold",
        )

    fig.tight_layout()
    return fig