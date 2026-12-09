# Urban Infrastructure & Service Accessibility Gap Audit

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
[![GeoPandas](https://img.shields.io/badge/GeoPandas-Spatial%20ETL-139C5A.svg)](https://geopandas.org/)
[![Uber H3](https://img.shields.io/badge/Index-Uber%20H3-black.svg)](https://h3geo.org/)
[![PySAL spopt](https://img.shields.io/badge/Optimization-PySAL%20MCLP-orange.svg)](https://pysal.org/spopt/)
[![Streamlit App](https://img.shields.io/badge/Live%20Dashboard-Streamlit-FF4B4B.svg)](https://urban-service-access-audit.streamlit.app/)

**Quantifying real-world healthcare service deserts and solving exact location-allocation optimization for new public primary healthcare facilities across Lagos State, Nigeria.**

🔗 **[Launch Interactive Decision Dashboard](https://urban-service-access-audit.streamlit.app/)**

---

## Executive Summary

Conventional infrastructure audits rely on straight-line (Euclidean) radius buffers and raw facility counts per district—masking real-world access bottlenecks caused by lagoon barriers, road network geometry, unpaved peri-urban tracks, and facility crowding.

This project audits primary and general healthcare accessibility across **4,075 populated Uber H3 Resolution 8 hexagons** representing **13,222,256 residents** and **2,887 deduplicated public/private health facilities** across all 20 Local Government Areas (LGAs) of Lagos State. By combining road-network travel-time routing (`148,602` nodes, `370,466` edges), capacity-weighted supply-demand modeling (**E2SFCA**), and **Maximal Covering Location Problem (MCLP)** integer programming, the pipeline pinpoints **where placing just 3 new facilities yields the highest net-new population coverage**.

### Headline Impact (3-Facility Capital Allocation)

| Metric | Current Baseline | With 3 Optimal Sites | Net Change |
| :--- | :---: | :---: | :---: |
| **Population within 15-min drive** | `13,012,125` (`98.41%`) | `13,028,030` (`98.53%`) | **`+15,905` (`+0.12 pp`)** |
| **Underserved population (>15-min drive)** | `210,131` (`1.59%`) | `194,226` (`1.47%`) | **`-15,905` (`-7.57%`)** |
| **15-min Euclidean vs. Network area bias** | `3,083.9 km²` vs. `1,602.8 km²` | — | **`+92.4%` straight-line overestimation** |
| **Priority target LGAs (`p = 3`)** | — | **Apapa, Ibeju Lekki, Kosofe** | Enforced `≥1.5 km` minimum spacing |

### Optimal 3-Site Capital Allocation Breakdown (15-Minute Drive Threshold)

| Rank | Target LGA | H3 Index (Res 8) | Coordinates (Lat, Lon) | Net-New Residents Covered | Newly Captured Hexagons |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **1** | **Apapa** | `88589cd6d3fffff` | `6.4349, 3.3931` | **`+6,151`** | `4` |
| **2** | **Ibeju Lekki** | `88589c8ed9fffff` | `6.4455, 3.6661` | **`+5,818`** | `9` |
| **3** | **Kosofe** | `88589c9315fffff` | `6.6368, 3.4137` | **`+3,936`** | `5` |

> **Key Policy Insight (Density vs. Dispersion Trade-Off):** While riverine and rural fringes in **Amuwo Odofin** (`44,301` underserved) and **Epe** (`37,718` underserved) exhibit the largest *total* underserved headcounts, their populations are spatially dispersed across creek islands and low-density settlements. Exact MILP optimization shows that fixed brick-and-mortar clinics achieve highest marginal return in **Apapa** (`+6,151` across 4 dense cells), **Ibeju Lekki** (threshold-invariant winner across 10-, 15-, and 20-minute cutoffs), and **Kosofe**, whereas riverine settlements require mobile clinics or water-ambulance interventions.

---

## Visual Findings

### 1. Straight-Line Buffers vs. Real Network Isochrones
At a 15-minute drive threshold (`16.99 km/h` length-weighted network speed), naive Euclidean buffers (`4.25 km` radius) overestimate reachable service area by **+92.4%** (`3,083.92 km²` vs. `1,602.77 km²`) by ignoring Lagos Lagoon crossings, expressway interchanges, and unpaved peri-urban roads.

![Network vs Euclidean Isochrones](reports/figures/01_network_vs_euclidean.png)

### 2. Capacity-Weighted Accessibility Hotspots (E2SFCA)
While Lagos achieves a **7.51-minute median drive** to the nearest facility, the **90th percentile jumps to 34.07 minutes**. Combining travel friction, facility tier capacity weights (`2,887` facilities), and population exposure isolates severe bottlenecks across **Amuwo Odofin**, **Epe**, **Badagry**, and **Ibeju Lekki**.

![Accessibility Gap Map](reports/figures/02_accessibility_gap_map.png)

### 3. Optimal Placement for 3 New Facilities (MCLP Solution)
Solving the Maximal Covering Location Problem under a 15-minute drive threshold and 1.5 km minimum spacing constraint identifies three candidate sites that capture **15,905 previously underserved residents** across 18 hexagons—cutting Lagos's >15-minute underserved population by **7.57%**.

![Optimal 3 Sites Impact](reports/figures/03_optimal_3_sites_impact.png)

---

## Methodology & Spatial Architecture

```text
WorldPop (100m Raster) ──┐
Admin Boundaries ────────┼──► H3 Grid (Res 8) ──► Demand Centroids ──┐
                         │                                           ├──► OD Travel-Time Matrix ──► E2SFCA Scores ──► MCLP Solver (p=3)
OSM Road Graph ──────────┼──► Speed Friction Model ──────────────────┤
Facility Registry ───────┴──► Deduplicated Supply Nodes ─────────────┘
```

* **Spatial Indexing (`src/grid.py`):** Tessellates Lagos State into 4,075 populated Uber H3 Resolution 8 hexagons (`~0.74 km²`) and aggregates WorldPop 2026 100m constrained population counts via exact zonal summation, filtering out water bodies and cells with `<10` residents.
* **Network Friction Modeling (`src/network.py`):** Extracts the strongly connected drive graph (`148,602` nodes, `370,466` edges) via OSMnx, imputes class-specific speeds with a 30% friction penalty on unpaved surfaces and 5 km/h access/egress snap connectors, and computes `1,527,895` Origin-Destination pairs via reverse Dijkstra.
* **Competition-Aware Accessibility (`src/accessibility.py`):** Implements the Enhanced Two-Step Floating Catchment Area (E2SFCA) method with step-decay weights (`0–10 min: 1.00`, `10–15 min: 0.68`, `15–20 min: 0.22`) and facility tier capacity weights (`Tertiary = 5.0`, `Secondary = 3.0`, `Primary = 1.0`, `Health Post = 0.6`).
* **Location-Allocation Optimization (`src/optimize.py`):** Masks existing 1 km facility buffers and uninhabited cells, then solves the Maximal Covering Location Problem (MCLP) via PySAL `spopt` and MILP branch-and-bound with pairwise 1.5 km spacing inequalities ($y_j + y_k \le 1$) to select `p = 3` sites maximizing newly covered residents.

---

## Data Sources

| Dataset | Source | Resolution / Coverage | Role in Pipeline |
| :--- | :--- | :--- | :--- |
| **Population Distribution** | WorldPop (2026 Constrained UN-adjusted) | `100m × 100m` GeoTIFF | Demand headcounts per H3 cell |
| **Road Network** | OpenStreetMap via OSMnx | `370,466` directed edges | Travel-time routing & isochrones |
| **Health Facilities** | GRID3 Nigeria v4.0 + OSM | `2,887` deduplicated points | Supply nodes & tier capacity weights |
| **Admin Boundaries** | geoBoundaries | 20 Lagos State LGAs | Study extent & LGA aggregation |

---

## Quickstart & Reproduction

```bash
# 1. Clone repository and install package
git clone https://github.com/Code-blize/urban-service-access-audit.git
cd urban-service-access-audit
make setup

# 2. Run the end-to-end spatial pipeline (or `python -m src.pipeline --skip-ingest` using cached data)
make pipeline

# 3. Run automated data & optimization constraint tests
make test

# 4. Launch the interactive Streamlit decision dashboard locally
make app
```

---

## Release & Deployment

Run these commands in your PowerShell terminal to generate the 3 PNG figures, verify all unit tests pass, push to GitHub, and tag `v1.0.0`:

```powershell
python -m src.visualize
pytest -v
git add src/visualize.py src/pipeline.py tests/ reports/figures/ Makefile .github/ README.md
git commit -m "feat(release): add publication cartography, CI tests, and executive README"
git tag -a v1.0.0 -m "Release v1.0.0: Lagos Healthcare Accessibility & Capital Allocation Audit"
git push origin main --tags
```

---

*This is for informational purposes only. For medical advice or diagnosis, consult a professional. AI responses may include mistakes.*
