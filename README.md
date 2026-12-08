# Urban Infrastructure & Service Accessibility Gap Audit

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
[![GeoPandas](https://img.shields.io/badge/GeoPandas-Spatial%20ETL-139C5A.svg)](https://geopandas.org/)
[![Uber H3](https://img.shields.io/badge/Index-Uber%20H3-black.svg)](https://h3geo.org/)
[![PySAL spopt](https://img.shields.io/badge/Optimization-PySAL%20MCLP-orange.svg)](https://pysal.org/spopt/)
[![Streamlit App](https://img.shields.io/badge/Live%20Dashboard-Streamlit-FF4B4B.svg)](https://your-app-name.streamlit.app)

**Quantifying real-world service deserts and optimizing capital allocation for new public primary healthcare facilities across [Lagos State / Study Metro].**

🔗 **[Launch Interactive Decision Dashboard](https://your-app-name.streamlit.app)** | 🗺️ **[Read Visual Case Study](https://your-storymap-or-article-link)**

---

## Executive Summary

Standard facility maps rely on straight-line (Euclidean) buffers and facility counts per district—masking severe access bottlenecks caused by road network geometry, unpaved peri-urban tracks, and facility overcrowding.

This project audits primary healthcare accessibility across **[X,XXX] populated H3 hexagons** representing **[XX.X million] residents**. By combining road-network travel-time routing, capacity-weighted supply-demand modeling (E2SFCA), and Maximal Covering Location Problem (MCLP) integer programming, the pipeline identifies **where placing just 3 new facilities yields the highest net-new population coverage**.

### Headline Impact (3-Facility Capital Allocation)

| Metric | Current Baseline | With 3 Optimal Sites | Net Change |
| :--- | :---: | :---: | :---: |
| **Population within 15-min drive** | `[XX.X%]` (`[X.XM]`) | `[XX.X%]` (`[X.XM]`) | **`+[X.X%]` (`+[XXX,XXX]` residents)** |
| **Mean travel time (underserved LGAs)** | `[XX.X min]` | `[XX.X min]` | **`-[X.X min]` (`-[XX%]`)** |
| **Euclidean vs. Network coverage gap** | `[XX.X%]` overestimated | — | Exposes straight-line bias |
| **Top priority target districts** | — | `[LGA 1, LGA 2, LGA 3]` | Highest marginal gain per site |

---

## Visual Findings

### 1. Straight-Line Buffers vs. Real Network Isochrones
Euclidean radius rings overestimate true 15-minute reachability by **[XX%]** in peri-urban corridors where waterways, expressway barriers, and unpaved local roads restrict direct travel.

![Network vs Euclidean Isochrones](reports/figures/01_network_vs_euclidean.png)

### 2. Capacity-Weighted Accessibility Hotspots (E2SFCA)
Dense urban cores often appear well-served by proximity alone, yet high population-to-facility ratios degrade effective access. Peri-urban districts suffer compounding penalties from both low facility density and high road-friction travel times.

![Accessibility Gap Map](reports/figures/02_accessibility_gap_map.png)

### 3. Optimal Placement for 3 New Facilities (MCLP Solution)
Solving the Maximal Covering Location Problem under a 15-minute drive threshold and 1.5 km minimum spacing constraint identifies three candidate locations that capture **[XXX,XXX] previously underserved residents**.

![Optimal 3 Sites Impact](reports/figures/03_optimal_3_sites_impact.png)

---

## Methodology & Spatial Architecture

```text
WorldPop (100m Raster) ──┐
Admin Boundaries ────────┼──► H3 Grid (Res 8) ──► Demand Centroids ──┐
                         │                                           ├──► OD Travel-Time Matrix ──► E2SFCA Scores ──► MCLP Solver (p=3)
OSM Road Graph ──────────┼──► Speed Friction Model ──────────────────┤
Facility Registry ───────┴──► Deduplicated Supply Nodes ─────────────┘
