Python pipeline for the QAEI (AERO70042) coursework: annual cruise-phase fuel burn, NOx and nvPM emissions, global ozone / PM2.5 response, mortality, contrail climate impact and monetised damage for a daily Heathrow-Boston A321neo, with a business-as-usual versus sulphur-free SAF comparison.

What it does
Basic method: Breguet fuel burn over 200 great-circle waypoints, BFFM2 NOx and nvPM, supplied GEOS-Chem responses (scaled by NOx / 28.1 Gg), supplied contrail data, VSL (USD 17.02M) and SCC (USD 226/tCO2e) valuation.

Advanced method (Set 1, emissions): Poll-Schumann fuel burn via pycontrails; NOx from (i) P3-T3 with an off-design pyCycle model thrust-matched to Poll-Schumann at five cruise points, (ii) BFFM2 per waypoint, (iii) DLR per waypoint; nvPM from MEEM.

SAF assessment: NOx x0.95, nvPM x0.5, sulphur removed, fuel price x2; benefit versus extra fuel cost, break-even fuel price and VSL.

The population grid is scaled uniformly from 7.35e9 to 8.2e9 (Tutorial 4 basis).

Requirements
Python 3.12 with the coursework environment (numpy, scipy, xarray, netCDF4, pandas, matplotlib, cartopy, pycontrails, tqdm). The advanced NOx method also needs:

text
pip install openmdao om-pycycle
If pyCycle is missing or the off-design solve fails, the code prints a warning and falls back to the design-mode multipoint method, then to a single cruise point.

Data layout
Pass the folder that contains Emissions, GCOutput and QAEI_Contrails from the QAEI coursework input data. Input files are only read, never modified.

Run
text
python main.py "path/to/CW Input Data" [jet_price_usd_per_bbl]
The optional second argument overrides the default jet fuel price (142.29 USD/bbl, IATA global average, week to 27 Nov 2026).

Outputs
Results are written next to the data folder (the parent of the data directory), not the current directory:

Results_Basic/ and Results_Advanced/ (with subfolders per NOx method, and the primary P3-T3 numerical.dat copied to the top level), each with numerical.dat, Fuelburn.png, Ozone.png, PM.png.

SAF_Assessment/ with BAU versus SAF numbers and break-even values.

A contrail uncertainty file (bootstrap 95% interval).

Headline results (final run)
Basic	P3-T3	BFFM2	DLR
NOx (t/yr)	100.5	124.4	136.8	121.3
Total damage (USD M/yr)	41.28	50.43	54.77	49.38
SAF benefit / extra fuel (USD M/yr)	1.76 / 10.09	2.18 / 11.37	2.39 / 11.37	2.12 / 11.37
Benefit / cost	0.174	0.191	0.210	0.187
Annual fuel 9.00 kt (Basic) and 10.14 kt (Poll-Schumann), CO2 28.45 and 32.06 kt.

Assumptions and limitations
The pyCycle model is generic and uncalibrated (assumed component efficiencies, example compressor/turbine maps); at matched thrust it burns about 11% less fuel than Poll-Schumann. No advanced method is validated against measured cruise emissions.

Only cruise is modelled; the contrail data assume the return leg equals the outbound leg.

Fuel price is an external input; the break-even price is the primary SAF result.

nvPM and sulphur benefits are not monetised (no coefficients in the course data).

Population is scaled uniformly (assumes equal growth in all regions).

Files
main.py - full pipeline (Basic, Advanced, SAF assessment).

uncertainty_runs.py - one-at-a-time sensitivity runs for the report's uncertainty table (optional).

README.md - this file.

Reproducibility
Run the exact command above with the supplied data; the contrail bootstrap uses a fixed random seed. Report numbers are taken from the generated numerical.dat files.
