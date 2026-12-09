import numpy as np
import pandas as pd
import pydeck as pdk

LAGOS_VIEW_STATE = pdk.ViewState(
    latitude=6.5244,
    longitude=3.4500,
    zoom=9.6,
    pitch=0,
    bearing=0,
)


def _color_scale_travel_time(minutes: np.ndarray) -> list[list[int]]:
    """5-step sequential palette from emerald (<=5 min) to crimson (>25 min)."""
    colors = []
    for m in minutes:
        if m <= 5.0:
            colors.append([16, 185, 129, 175])   # Emerald
        elif m <= 10.0:
            colors.append([52, 211, 153, 175])   # Light green
        elif m <= 15.0:
            colors.append([250, 204, 21, 180])   # Amber
        elif m <= 25.0:
            colors.append([249, 115, 22, 195])   # Orange
        else:
            colors.append([225, 29, 72, 210])    # Crimson bottleneck
    return colors


def _color_scale_vulnerability(svi: np.ndarray) -> list[list[int]]:
    """4-tier Service Vulnerability Index color mapping."""
    colors = []
    for val in svi:
        if val < 25.0:
            colors.append([30, 64, 175, 145])    # Low (Deep blue)
        elif val < 50.0:
            colors.append([14, 165, 233, 165])   # Moderate (Sky)
        elif val < 75.0:
            colors.append([245, 158, 11, 190])   # High (Amber)
        else:
            colors.append([220, 38, 38, 215])    # Critical (Red)
    return colors


def _color_scale_e2sfca(scores: np.ndarray) -> list[list[int]]:
    """Quantile-based color scale for E2SFCA capacity-to-demand score."""
    q25, q50, q75 = np.quantile(scores, [0.25, 0.50, 0.75])
    colors = []
    for s in scores:
        if s <= q25:
            colors.append([225, 29, 72, 200])    # Lowest capacity access
        elif s <= q50:
            colors.append([249, 115, 22, 185])
        elif s <= q75:
            colors.append([56, 189, 248, 170])
        else:
            colors.append([16, 185, 129, 180])   # Highest capacity access
    return colors


def build_baseline_map(
    hex_df: pd.DataFrame,
    fac_df: pd.DataFrame,
    metric_mode: str = "Drive Time to Nearest Facility (min)",
    show_facilities: bool = False,
) -> pdk.Deck:
    """Render 2D H3 choropleth for baseline accessibility audit."""
    plot_df = pd.DataFrame(
        {
            "h3_index": hex_df["h3_index"].astype(str),
            "lga_name": hex_df["lga_name"].astype(str),
            "population": hex_df["population"].round(0).astype(int),
            "min_travel_time_min": hex_df["min_travel_time_min"].round(1),
            "e2sfca_score": hex_df["e2sfca_score"].round(2),
            "vulnerability_index": hex_df["vulnerability_index"].round(1),
            "vulnerability_tier": hex_df["vulnerability_tier"].astype(str),
            "facilities_within_15min": hex_df["facilities_within_15min"].astype(int),
        }
    )

    if metric_mode == "Service Vulnerability Index (0-100)":
        plot_df["fill_color"] = _color_scale_vulnerability(plot_df["vulnerability_index"].to_numpy())
    elif metric_mode == "E2SFCA Capacity Score (per 10k)":
        plot_df["fill_color"] = _color_scale_e2sfca(plot_df["e2sfca_score"].to_numpy())
    else:
        plot_df["fill_color"] = _color_scale_travel_time(plot_df["min_travel_time_min"].to_numpy())

    layers = [
        pdk.Layer(
            "H3HexagonLayer",
            data=plot_df,
            get_hexagon="h3_index",
            get_fill_color="fill_color",
            get_line_color=[255, 255, 255, 35],
            line_width_min_pixels=1,
            stroked=True,
            filled=True,
            extruded=False,
            pickable=True,
            auto_highlight=True,
        )
    ]

    if show_facilities and not fac_df.empty:
        fac_plot = pd.DataFrame(
            {
                "facility_name": fac_df["facility_name"].astype(str),
                "capacity_tier": fac_df["capacity_tier"].astype(str),
                "lga_name": fac_df["lga_name"].astype(str),
                "lon": fac_df["lon"].astype(float),
                "lat": fac_df["lat"].astype(float),
            }
        )
        layers.append(
            pdk.Layer(
                "ScatterplotLayer",
                data=fac_plot,
                get_position=["lon", "lat"],
                get_fill_color=[255, 255, 255, 190],
                get_radius=140,
                radius_min_pixels=2,
                radius_max_pixels=5,
                pickable=False,
            )
        )

    tooltip = {
        "html": (
            "<b>LGA:</b> {lga_name}<br/>"
            "<b>H3 Cell:</b> {h3_index}<br/>"
            "<b>Population:</b> {population}<br/>"
            "<b>Nearest Drive Time:</b> {min_travel_time_min} min<br/>"
            "<b>Facilities ≤15 min:</b> {facilities_within_15min}<br/>"
            "<b>E2SFCA Score:</b> {e2sfca_score} / 10k<br/>"
            "<b>Vulnerability Index:</b> {vulnerability_index} ({vulnerability_tier})"
        ),
        "style": {
            "backgroundColor": "#0f172a",
            "color": "#f8fafc",
            "border": "1px solid #334155",
            "borderRadius": "6px",
            "fontSize": "12px",
        },
    }

    return pdk.Deck(
        layers=layers,
        initial_view_state=LAGOS_VIEW_STATE,
        map_style="https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",
        tooltip=tooltip,
    )


def build_simulator_map(
    sim_df: pd.DataFrame,
    sites_df: pd.DataFrame,
    active_ranks: list[int],
) -> pdk.Deck:
    """Render before/after capital simulation highlighting newly covered hexagons & proposed sites."""
    colors = []
    status_labels = []

    for is_under_base, is_newly_cov, is_still_under in zip(
        sim_df["is_underserved_15min"],
        sim_df["sim_newly_covered"],
        sim_df["sim_is_underserved"],
    ):
        if is_newly_cov:
            colors.append([16, 185, 129, 230])    # Bright emerald: Newly captured <=15 min!
            status_labels.append("Newly Captured (<=15 min)")
        elif is_still_under:
            colors.append([225, 29, 72, 195])     # Crimson: Remains >15 min underserved
            status_labels.append("Still Underserved (>15 min)")
        else:
            colors.append([51, 65, 85, 85])       # Muted slate: Already served at baseline
            status_labels.append("Served at Baseline (<=15 min)")

    plot_df = pd.DataFrame(
        {
            "h3_index": sim_df["h3_index"].astype(str),
            "lga_name": sim_df["lga_name"].astype(str),
            "population": sim_df["population"].round(0).astype(int),
            "base_time": sim_df["min_travel_time_min"].round(1),
            "new_time": sim_df["sim_drive_time_min"].round(1),
            "saved_time": sim_df["sim_time_saved_min"].round(1),
            "status": status_labels,
            "fill_color": colors,
        }
    )

    layers = [
        pdk.Layer(
            "H3HexagonLayer",
            data=plot_df,
            get_hexagon="h3_index",
            get_fill_color="fill_color",
            get_line_color=[255, 255, 255, 30],
            line_width_min_pixels=1,
            stroked=True,
            filled=True,
            extruded=False,
            pickable=True,
            auto_highlight=True,
        )
    ]

    active_sites = sites_df[sites_df["site_rank"].isin(active_ranks)].copy()
    if not active_sites.empty:
        sites_plot = pd.DataFrame(
            {
                "site_label": active_sites["site_label"].astype(str),
                "h3_index": active_sites["h3_index"].astype(str),
                "marginal_pop": active_sites["marginal_newly_covered_pop"].round(0).astype(int),
                "lon": active_sites["centroid_lon"].astype(float),
                "lat": active_sites["centroid_lat"].astype(float),
            }
        )
        # Outer halo + bright cyan core marker for proposed capital sites
        layers.append(
            pdk.Layer(
                "ScatterplotLayer",
                data=sites_plot,
                get_position=["lon", "lat"],
                get_fill_color=[56, 189, 248, 90],
                get_radius=1200,
                pickable=False,
            )
        )
        layers.append(
            pdk.Layer(
                "ScatterplotLayer",
                data=sites_plot,
                get_position=["lon", "lat"],
                get_fill_color=[56, 189, 248, 255],
                get_line_color=[255, 255, 255, 255],
                line_width_min_pixels=2,
                stroked=True,
                get_radius=550,
                radius_min_pixels=7,
                pickable=True,
            )
        )

    tooltip = {
        "html": (
            "<b>LGA:</b> {lga_name}<br/>"
            "<b>Status:</b> {status}<br/>"
            "<b>Population:</b> {population}<br/>"
            "<b>Baseline Drive:</b> {base_time} min → <b>Post-Site Drive:</b> {new_time} min<br/>"
            "<b>Time Saved:</b> -{saved_time} min"
        ),
        "style": {
            "backgroundColor": "#0f172a",
            "color": "#f8fafc",
            "border": "1px solid #334155",
            "borderRadius": "6px",
            "fontSize": "12px",
        },
    }

    return pdk.Deck(
        layers=layers,
        initial_view_state=LAGOS_VIEW_STATE,
        map_style="https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",
        tooltip=tooltip,
    )