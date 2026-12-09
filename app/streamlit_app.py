from pathlib import Path
import pandas as pd
import geopandas as gpd
import streamlit as st

from components.metrics import (
    render_kpi_card,
    simulate_capital_scenario,
    plot_lga_bottlenecks,
    plot_distortion_comparison,
)
from components.maps import build_baseline_map, build_simulator_map

st.set_page_config(
    page_title="Lagos Healthcare Accessibility & Capital Allocation Audit",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

PROCESSED_DIR = Path("data/processed")
CSS_PATH = Path("app/assets/style.css")


def inject_css() -> None:
    if CSS_PATH.exists():
        st.markdown(f"<style>{CSS_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


@st.cache_data(show_spinner="Loading spatial audit layers...")
def load_dashboard_data() -> dict:
    hex_gdf = gpd.read_parquet(PROCESSED_DIR / "post_intervention_scores.parquet")
    hex_df = pd.DataFrame(hex_gdf.drop(columns=["geometry"]))

    fac_gdf = gpd.read_parquet(PROCESSED_DIR / "facilities_scored.parquet").to_crs("EPSG:4326")
    fac_df = pd.DataFrame(
        {
            "facility_id": fac_gdf["facility_id"],
            "facility_name": fac_gdf["facility_name"],
            "capacity_tier": fac_gdf["capacity_tier"],
            "lga_name": fac_gdf["lga_name"],
            "lon": fac_gdf.geometry.x,
            "lat": fac_gdf.geometry.y,
        }
    )

    sites_gdf = gpd.read_file(PROCESSED_DIR / "optimal_sites_top3.geojson")
    sites_df = pd.DataFrame(sites_gdf.drop(columns=["geometry"]))

    lga_df = pd.read_csv(PROCESSED_DIR / "lga_accessibility_summary.csv")
    distortion_df = pd.read_csv(PROCESSED_DIR / "euclidean_vs_network_summary.csv")
    sensitivity_df = pd.read_csv(PROCESSED_DIR / "optimization_sensitivity.csv")

    return {
        "hex_df": hex_df,
        "fac_df": fac_df,
        "sites_df": sites_df,
        "lga_df": lga_df,
        "distortion_df": distortion_df,
        "sensitivity_df": sensitivity_df,
    }


def main() -> None:
    inject_css()
    data = load_dashboard_data()
    hex_df = data["hex_df"]
    fac_df = data["fac_df"]
    sites_df = data["sites_df"]
    lga_df = data["lga_df"]
    distortion_df = data["distortion_df"]
    sensitivity_df = data["sensitivity_df"]

    # Sidebar Navigation & Filters
    st.sidebar.title("Audit Controls")
    st.sidebar.caption("Lagos State • 4,075 H3 Res-8 Hexagons • 2,887 Facilities")

    lga_options = ["All Lagos State (20 LGAs)"] + sorted(hex_df["lga_name"].unique().tolist())
    selected_lga = st.sidebar.selectbox("Filter Focus Area", lga_options)

    if selected_lga != "All Lagos State (20 LGAs)":
        filtered_hex = hex_df[hex_df["lga_name"] == selected_lga].copy()
        filtered_fac = fac_df[fac_df["lga_name"] == selected_lga].copy()
    else:
        filtered_hex = hex_df
        filtered_fac = fac_df

    st.sidebar.markdown("---")
    st.sidebar.subheader("Methodology Highlights")
    st.sidebar.markdown(
        """
        - **Routing:** Road-friction Dijkstra over 370,466 OSM edges (unpaved speed penalties applied).
        - **Competition:** E2SFCA capacity-to-demand ratio with step decay (`0–10`, `10–15`, `15–20` min).
        - **Optimization:** Exact MILP Maximal Covering Location Problem (`p = 3`, `1.5 km` min spacing).
        """
    )

    # Header
    st.title("Urban Healthcare Accessibility & Capital Allocation Audit")
    st.markdown(
        '<div class="section-caption">'
        "Quantifying network travel-time bottlenecks across <b>13.22M Lagos residents</b> and solving "
        "where <b>3 new public facilities</b> capture the highest underserved population."
        "</div>",
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3 = st.tabs(
        [
            "1. Baseline Gap Explorer",
            "2. 3-Site Capital Simulator",
            "3. Neighborhood Priority Table",
        ]
    )

    # -------------------------------------------------------------------------
    # TAB 1: BASELINE GAP EXPLORER
    # -------------------------------------------------------------------------
    with tab1:
        tot_pop = float(filtered_hex["population"].sum())
        served_15 = float(filtered_hex.loc[~filtered_hex["is_underserved_15min"], "population"].sum())
        underserved_15 = tot_pop - served_15
        median_drive = float(filtered_hex["min_travel_time_min"].median())
        median_e2sfca = float(filtered_hex["e2sfca_score"].median())

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            render_kpi_card("Audited Population", f"{tot_pop:,.0f}", f"{len(filtered_hex):,} populated H3 cells")
        with c2:
            render_kpi_card(
                "15-Min Drive Coverage",
                f"{(served_15 / tot_pop * 100):.2f}%" if tot_pop > 0 else "0%",
                f"{served_15:,.0f} residents within 15 min",
            )
        with c3:
            render_kpi_card(
                "Underserved (>15 Min)",
                f"{underserved_15:,.0f}",
                "Concentrated in lagoon & peri-urban corridors",
                warn=True,
            )
        with c4:
            render_kpi_card(
                "Median Nearest Drive",
                f"{median_drive:.1f} min",
                f"Median E2SFCA: {median_e2sfca:.2f} / 10k pop",
            )

        ctrl_col1, ctrl_col2 = st.columns([2, 1])
        with ctrl_col1:
            metric_choice = st.radio(
                "Map Choropleth Layer",
                [
                    "Drive Time to Nearest Facility (min)",
                    "Service Vulnerability Index (0-100)",
                    "E2SFCA Capacity Score (per 10k)",
                ],
                horizontal=True,
            )
        with ctrl_col2:
            show_fac = st.checkbox("Overlay Existing Facilities (2,887)", value=False)

        deck_base = build_baseline_map(
            hex_df=filtered_hex,
            fac_df=filtered_fac,
            metric_mode=metric_choice,
            show_facilities=show_fac,
        )
        st.pydeck_chart(deck_base, use_container_width=True, height=500)

        st.markdown("### Empirical Bottlenecks & Straight-Line Distortion")
        chart_col1, chart_col2 = st.columns(2)
        with chart_col1:
            st.pyplot(plot_lga_bottlenecks(lga_df, top_n=10), use_container_width=True)
        with chart_col2:
            st.pyplot(plot_distortion_comparison(distortion_df), use_container_width=True)
            st.caption(
                "At the 15-minute threshold, straight-line Euclidean buffers overestimate reachable service "
                "area by **+92.4%** (3,084 km² vs. 1,603 km²) by ignoring lagoon barriers and road geometry."
            )

    # -------------------------------------------------------------------------
    # TAB 2: 3-SITE CAPITAL SIMULATOR
    # -------------------------------------------------------------------------
    with tab2:
        st.markdown(
            "Toggle the **3 MILP-optimal facility placements** below to simulate marginal population "
            "gains and drive-time reductions in real time:"
        )

        tog_cols = st.columns(3)
        active_ranks = []
        for idx, row in sites_df.iterrows():
            rank = int(row["site_rank"])
            with tog_cols[idx]:
                checked = st.checkbox(
                    f"Site {rank}: {row['lga_name']} (+{row['marginal_newly_covered_pop']:,.0f} pop)",
                    value=True,
                    key=f"site_toggle_{rank}",
                )
                st.caption(
                    f"H3 `{row['h3_index']}` • Lat/Lon: `{row['centroid_lat']:.4f}, {row['centroid_lon']:.4f}` • "
                    f"Captures `{int(row['newly_covered_hex_count'])}` underserved hexagons"
                )
                if checked:
                    active_ranks.append(rank)

        sim_df, sim_stats = simulate_capital_scenario(hex_df, active_ranks=active_ranks, threshold_min=15.0)

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_kpi_card(
                "Active Proposed Sites",
                f"{len(active_ranks)} / 3",
                "1.5 km minimum spacing enforced",
            )
        with k2:
            render_kpi_card(
                "Net-New Residents Covered",
                f"+{sim_stats['net_new_pop']:,.0f}",
                f"Across {sim_stats['newly_covered_hexes']} newly captured hexagons",
            )
        with k3:
            render_kpi_card(
                "Underserved Population Cut",
                f"-{sim_stats['reduction_pct']:.2f}%",
                f"{sim_stats['post_underserved_pop']:,.0f} remaining (>15 min)",
            )
        with k4:
            render_kpi_card(
                "Underserved Mean Drive",
                f"{sim_stats['post_u_time']:.2f} min",
                f"-{sim_stats['time_drop_min']:.2f} min vs. {sim_stats['base_u_time']:.2f} min baseline",
            )

        st.markdown(
            "**Legend:** 🟩 **Emerald** = Newly captured within 15 min | "
            "🟥 **Crimson** = Still >15 min underserved | "
            "🔵 **Cyan Pin** = Active proposed facility site"
        )
        deck_sim = build_simulator_map(sim_df=sim_df, sites_df=sites_df, active_ranks=active_ranks)
        st.pydeck_chart(deck_sim, use_container_width=True, height=520)

        with st.expander("View Multi-Threshold Sensitivity Analysis (10 / 15 / 20 Min)"):
            st.dataframe(sensitivity_df, use_container_width=True, hide_index=True)

    # -------------------------------------------------------------------------
    # TAB 3: NEIGHBORHOOD PRIORITY TABLE
    # -------------------------------------------------------------------------
    with tab3:
        st.subheader("LGA-Level Infrastructure & Service Gap Ranking")
        st.dataframe(
            lga_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "lga_name": "LGA",
                "total_population": st.column_config.NumberColumn("Population", format="%d"),
                "facility_count": st.column_config.NumberColumn("Facilities", format="%d"),
                "facilities_per_100k": st.column_config.NumberColumn("Fac / 100k", format="%.2f"),
                "pop_within_15min_pct": st.column_config.NumberColumn("<=15m Coverage (%)", format="%.2f%%"),
                "underserved_pop_15min": st.column_config.NumberColumn("Underserved (>15m)", format="%d"),
                "pop_weighted_drive_min": st.column_config.NumberColumn("Weighted Drive (min)", format="%.2f"),
                "pop_weighted_e2sfca": st.column_config.NumberColumn("E2SFCA Score", format="%.3f"),
                "pop_weighted_svi": st.column_config.NumberColumn("Vulnerability Index", format="%.1f"),
            },
        )

        st.subheader("Hexagon-Level Priority Export (Underserved & High-Vulnerability Cells)")
        export_cols = [
            "h3_index",
            "lga_name",
            "population",
            "pop_density_km2",
            "min_travel_time_min",
            "post_min_travel_time_min",
            "time_saved_min",
            "facilities_within_15min",
            "e2sfca_score",
            "vulnerability_index",
            "vulnerability_tier",
            "newly_covered_15min",
            "centroid_lat",
            "centroid_lon",
        ]
        priority_hex = (
            filtered_hex[export_cols]
            .sort_values(by=["vulnerability_index", "population"], ascending=[False, False])
            .reset_index(drop=True)
        )

        st.dataframe(priority_hex.head(100), use_container_width=True, hide_index=True)

        csv_bytes = priority_hex.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Full Hexagon Audit CSV",
            data=csv_bytes,
            file_name=f"lagos_healthcare_gap_audit_{selected_lga.lower().replace(' ', '_')}.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()