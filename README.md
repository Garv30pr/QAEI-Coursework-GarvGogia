# QAEI coursework: LHR–BOS A321neo environmental impact and SAF assessment

Python pipeline for the QAEI (AERO70042) coursework. It computes the annual cruise-phase fuel burn, NOx and nvPM emissions, global ozone and PM2.5 response, mortality, contrail climate impact and monetised damage for a daily Heathrow–Boston A321neo (2 × PW1100G), and compares business as usual with a sulphur-free SAF.

## Methods

**Basic**
- Breguet fuel burn over 200 great-circle waypoints
- BFFM2 NOx and nvPM
- Supplied GEOS-Chem responses, scaled by NOx / 28.1 Gg
- Supplied contrail data
- VSL (USD 17.02M) and SCC (USD 226 per tCO2e) valuation

**Advanced (Set 1, emissions)**
- Poll–Schumann fuel burn via pycontrails
- NOx from three methods: (i) P3–T3 with an off-design pyCycle model thrust-matched to Poll–Schumann at five cruise points, (ii) BFFM2 per waypoint, (iii) DLR per waypoint
- nvPM from MEEM

**SAF assessment**
- NOx × 0.95, nvPM × 0.5, sulphur removed, fuel price × 2
- Benefit against extra fuel cost, break-even fuel price and VSL

The 2015 population grid is scaled uniformly from 7.35e9 to 8.2e9 (Tutorial 4 basis).

## Requirements

Python 3.12 with the coursework environment: numpy, scipy, xarray, netCDF4, pandas, matplotlib, cartopy, pycontrails, tqdm.

The advanced NOx method also needs:

```bash
pip install openmdao om-pycycle
```

If pyCycle is missing or the off-design solve fails, `main.py` prints a warning and falls back to the design-mode multipoint method, then to a single cruise point.

## Usage

**1. Main pipeline.** Pass the folder that contains `Emissions`, `GCOutput` and `QAEI_Contrails` (input files are only read):

```bash
python main.py "path/to/CW Input Data"
```

Results are written to the parent of the data folder.

**2. SAF assessment.** Pass the folder that contains `Results_Basic/` and `Results_Advanced/`. An optional second argument overrides the jet fuel price in USD per barrel (default 142.29, IATA global average, week to 27 Nov 2026):

```bash
python saf_assessment.py "path/to/results_folder" [jet_price_usd_per_bbl]
```

## Outputs

| Folder | Contents |
|---|---|
| `Results_Basic/` | `numerical.dat`, `Fuelburn.png`, `Ozone.png`, `PM.png` |
| `Results_Advanced/` | The same files for the primary P3–T3 method at the top level, plus one subfolder per NOx method (`P3T3_pyCycle`, `BFFM2_waypoint`, `DLR_waypoint`) |
| `SAF_Assessment/` | `saf_assessment.dat`, `saf_results.json` (BAU against SAF for the Basic case and each advanced method, at the chosen and the low fuel price) |

A contrail uncertainty file (bootstrap 95% interval) is also written.

## Headline results

| | Basic | P3–T3 | BFFM2 | DLR |
|---|---|---|---|---|
| NOx (t/yr) | 100.5 | 124.4 | 136.8 | 121.3 |
| Total damage (USD M/yr) | 41.28 | 50.43 | 54.77 | 49.38 |
| SAF benefit / extra fuel (USD M/yr) | 1.76 / 10.09 | 2.18 / 11.37 | 2.39 / 11.37 | 2.12 / 11.37 |
| Benefit / cost | 0.174 | 0.191 | 0.210 | 0.187 |

Annual fuel burn is 9.00 kt (Basic) and 10.14 kt (Poll–Schumann); CO2 is 28.45 and 32.06 kt.

## Assumptions and limitations

- The pyCycle model is generic and uncalibrated (assumed component efficiencies, example compressor and turbine maps). At matched thrust it burns about 11% less fuel than Poll–Schumann.
- No advanced method is validated against measured cruise emissions.
- Only cruise is modelled. The contrail data assume the return leg equals the outbound leg.
- The fuel price is an external input; the break-even price is the primary SAF result.
- nvPM and sulphur benefits are not monetised (the course data has no coefficients for them).
- Population is scaled uniformly, which assumes equal growth in all regions.

## Files

| File | Purpose |
|---|---|
| `main.py` | Basic and Advanced pipeline |
| `saf_assessment.py` | SAF cost–benefit assessment (reads the `numerical.dat` files) |
| `uncertainty_runs.py` | One-at-a-time sensitivity runs for the report's uncertainty table (optional) |
| `README.md` | This file |

## Reproducibility

Run the commands above with the supplied data. Report numbers are taken from the generated `numerical.dat` files and from `SAF_Assessment/saf_assessment.dat`.
