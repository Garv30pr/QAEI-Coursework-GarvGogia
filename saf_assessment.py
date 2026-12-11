#!/usr/bin/env python3
"""
QAEI SAF cost-benefit assessment (saf_assessment.py)

Compares business-as-usual (BAU, conventional Jet A-1) with a sulphur-free SAF that gives
5 % less NOx, 50 % fewer particles and costs twice as much (coursework specification, p. 3).

Usage:
    python saf_assessment.py [results_root] [jet_price_usd_per_bbl]

`results_root` is the folder containing Results_Basic/ and Results_Advanced/ written by main.py
(default: current directory). The script reads their numerical.dat files and writes
`SAF_Assessment/saf_assessment.dat` and `SAF_Assessment/saf_results.json` into `results_root`.

Framework assumptions (all stated in the report):
  * NOx-linked terms (ozone, PM2.5 mortality, NOx CO2e) scale with NOx, i.e. x0.95 for SAF.
  * Tailpipe CO2 and contrail forcing are unchanged (no life-cycle or contrail data supplied).
  * nvPM and sulphur reductions have no damage coefficient, so they are not monetised.
  * The jet-fuel price is an EXTERNAL input (IATA Jet Fuel Price Monitor, week to 27 Nov 2026).
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

# ---- Scenario parameters (specification, p. 3) ----
SAF_NOX_FACTOR = 0.95            # 5 % less NOx
SAF_PARTICLE_FACTOR = 0.50       # 50 % fewer particles
SAF_PRICE_FACTOR = 2.0           # twice the price of conventional jet fuel

# ---- Route / valuation constants (same as main.py) ----
FLIGHTS_PER_YEAR = 730.0
SEATS = 206
SCC_USD_PER_TONNE = 226.0                                    # Tutorial 4, USD(2024)
VSL_USD = 7.4e6 * 1.86 ** 0.7 * 1.49                         # Tutorial 4 value, ~$17.02M
VSL_STRICT_REAL_USD = 7.4e6 * 1.2508 ** 0.7 * 1.4878         # real-GDP reading (sensitivity), ~$12.9M

# ---- External fuel-price inputs (NOT in the coursework materials) ----
BBL_PER_TONNE = 7.88             # Jet A-1 at ~0.80 kg/L
JET_PRICE_USD_BBL_DEFAULT = 142.29   # IATA global average, week to 27 Nov 2026
JET_PRICE_USD_BBL_2025 = 96.0        # IATA, Nov 2025 (low case)

# ---- Sulphur (cruise_emissions in main.py: 600 ppm S, 98 % to SO2) ----
SULPHUR_FRACTION = 6e-4
SO2_CONVERSION = 0.98

ADVANCED_METHODS = ("P3T3_pyCycle", "BFFM2_waypoint", "DLR_waypoint")


def dms_to_deg(deg: float, minutes: float, seconds: float, direction: str) -> float:
    val = deg + minutes / 60.0 + seconds / 3600.0
    return -val if direction.upper() in ("S", "W") else val


def great_circle_km(origin: tuple, destination: tuple, radius_km: float = 6371.0) -> float:
    """Haversine distance (km), identical to the mission distance used in main.py."""
    lat1, lon1, lat2, lon2 = map(math.radians, (*origin, *destination))
    a = math.sin((lat2 - lat1) / 2.0) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2.0) ** 2
    return radius_km * 2.0 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def read_numerical_dat(path: Path) -> dict:
    """Read 'Key: value' lines of a numerical.dat file into a dict of floats."""
    values = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            match = re.match(r"\s*([A-Za-z0-9_]+):\s*([-+0-9.eE]+)\s*$", line)
            if match:
                values[match.group(1)] = float(match.group(2))
    return values


def make_case(name: str, d: dict) -> dict:
    """One BAU case (annual quantities) from a numerical.dat dictionary."""
    return dict(
        name=name,
        fuel_kg=d["Annual_cruise_fuel_burn_kg"],
        nox_kg=d["Annual_cruise_NOx_kg"],
        nvpm_n=d["Annual_cruise_nvPM_particles"],
        o3_tg=d["Global_ozone_change_Tg"],
        o3_morts=d["Global_ozone_mortalities"],
        pm_morts=d["Global_PM25_mortalities"],
        co2_t=d["Climate_impact_CO2_tCO2_eq"],
        nox_t=d["Climate_impact_NOx_tCO2_eq"],
        con_t=d["Climate_impact_contrails_tCO2_eq"],
    )


def damage_costs(case: dict, vsl: float, scc: float) -> dict:
    """Monetised environmental damage (USD per year), as in monetize_impacts() of main.py."""
    k = dict(co2=case["co2_t"] * scc, nox=case["nox_t"] * scc, contrail=case["con_t"] * scc,
             o3=case["o3_morts"] * vsl, pm=case["pm_morts"] * vsl)
    k["climate"] = k["co2"] + k["nox"] + k["contrail"]
    k["health"] = k["o3"] + k["pm"]
    k["total"] = k["climate"] + k["health"]
    return k


def apply_saf(case: dict, contrail_factor: float = 1.0) -> dict:
    """SAF scenario: NOx-linked terms x0.95, particles x0.5, CO2 unchanged."""
    saf = dict(case)
    saf["name"] = case["name"] + " SAF"
    for key in ("nox_kg", "o3_tg", "o3_morts", "pm_morts", "nox_t"):
        saf[key] = case[key] * SAF_NOX_FACTOR
    saf["nvpm_n"] = case["nvpm_n"] * SAF_PARTICLE_FACTOR
    saf["con_t"] = case["con_t"] * contrail_factor
    return saf


def assess(cases: list, vsl: float, scc: float, ask: float, price_usd_bbl: float) -> dict:
    """BAU-vs-SAF cost-benefit for every case at the chosen and the 2025 fuel price."""
    out = {"_meta": dict(vsl=vsl, scc=scc, ask=ask, price_usd_bbl=price_usd_bbl,
                         vsl_strict_real=VSL_STRICT_REAL_USD)}
    for c in cases:
        res = {}
        bau, saf = damage_costs(c, vsl, scc), damage_costs(apply_saf(c), vsl, scc)
        benefit = bau["total"] - saf["total"]
        for label, price in (("price_now", price_usd_bbl), ("price_2025", JET_PRICE_USD_BBL_2025)):
            price_kg = price * BBL_PER_TONNE / 1000.0
            extra_fuel = (SAF_PRICE_FACTOR - 1.0) * price_kg * c["fuel_kg"]
            res[label] = dict(
                price_usd_bbl=price, price_usd_kg=price_kg, bau=bau, saf=saf,
                env_benefit=benefit, extra_fuel_cost=extra_fuel,
                net_benefit=benefit - extra_fuel, benefit_cost_ratio=benefit / extra_fuel,
                breakeven_usd_bbl=benefit / c["fuel_kg"] * 1000.0 / BBL_PER_TONNE,
                gap_usd=extra_fuel - benefit, gap_deaths=(extra_fuel - benefit) / vsl,
                gap_tco2e=(extra_fuel - benefit) / scc,
                # hypothetical (outside the specification): SAF also removes all life-cycle CO2
                bc_full_lifecycle=(benefit + bau["co2"]) / extra_fuel,
            )
        # Contrail response to the 50 % particle cut is not in the supplied data: bracket it.
        res["contrail_sens"] = {
            f"k={k:.2f}": bau["total"] - damage_costs(apply_saf(c, k), vsl, scc)["total"]
            for k in (1.0, 0.75, 0.5, 0.0)}
        strict_bau = damage_costs(c, VSL_STRICT_REAL_USD, scc)
        strict_saf = damage_costs(apply_saf(c), VSL_STRICT_REAL_USD, scc)
        res["benefit_strict_vsl"] = strict_bau["total"] - strict_saf["total"]
        res["ask_cost_bau"] = bau["total"] / ask
        res["climate_share_bau"] = bau["climate"] / bau["total"]
        res["deaths_bau"] = c["o3_morts"] + c["pm_morts"]
        res["deaths_saf"] = res["deaths_bau"] * SAF_NOX_FACTOR
        res["nvpm_particles_avoided"] = c["nvpm_n"] * (1.0 - SAF_PARTICLE_FACTOR)
        res["so2_t_avoided"] = SO2_CONVERSION * SULPHUR_FRACTION * 2.0 * c["fuel_kg"] / 1000.0
        out[c["name"]] = dict(case=c, **res)
    return out


def write_outputs(res: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "saf_results.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, default=float)
    meta = res["_meta"]
    with open(out_dir / "saf_assessment.dat", "w", encoding="utf-8") as f:
        f.write(f"VSL_USD: {meta['vsl']:.6e}\nSCC_USD_per_t: {meta['scc']:.1f}\nASK: {meta['ask']:.6e}\n")
        f.write(f"Jet_price_USD_per_bbl: {meta['price_usd_bbl']:.2f} "
                f"(external IATA input; low case {JET_PRICE_USD_BBL_2025:.0f})\n")
        for name, v in res.items():
            if name.startswith("_"):
                continue
            f.write(f"\n[{name}]\n")
            for label in ("price_now", "price_2025"):
                r = v[label]
                f.write(f"-- {label} ({r['price_usd_bbl']:.2f} USD/bbl)\n")
                f.write(f"BAU_environmental_cost_USD: {r['bau']['total']:.6e}\n")
                f.write(f"SAF_environmental_cost_USD: {r['saf']['total']:.6e}\n")
                f.write(f"Environmental_benefit_USD: {r['env_benefit']:.6e}\n")
                f.write(f"Extra_fuel_cost_USD: {r['extra_fuel_cost']:.6e}\n")
                f.write(f"Net_benefit_USD: {r['net_benefit']:.6e}\n")
                f.write(f"Benefit_cost_ratio: {r['benefit_cost_ratio']:.4f}\n")
                f.write(f"Breakeven_jet_price_USD_per_bbl: {r['breakeven_usd_bbl']:.2f}\n")
                f.write(f"Hypothetical_full_lifecycle_CO2_benefit_cost_ratio: {r['bc_full_lifecycle']:.4f}\n")
            f.write(f"BAU_cost_per_ASK_USD: {v['ask_cost_bau']:.5f}  climate_share: {100 * v['climate_share_bau']:.1f}%\n")
            f.write(f"Deaths_BAU: {v['deaths_bau']:.4f}  Deaths_SAF: {v['deaths_saf']:.4f}\n")
            f.write(f"SO2_avoided_t: {v['so2_t_avoided']:.2f}  "
                    f"nvPM_particles_avoided (not monetised): {v['nvpm_particles_avoided']:.4e}\n")
            f.write("Benefit_vs_SAF_contrail_response_k (USD): "
                    + ", ".join(f"{k}: {b:.3e}" for k, b in v["contrail_sens"].items()) + "\n")
            f.write(f"Benefit_with_strict_real_GDP_VSL_USD: {v['benefit_strict_vsl']:.6e}\n")


def main() -> None:
    results_root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").expanduser().resolve()
    price_usd_bbl = float(sys.argv[2]) if len(sys.argv) > 2 else JET_PRICE_USD_BBL_DEFAULT

    basic_file = results_root / "Results_Basic" / "numerical.dat"
    if not basic_file.is_file():
        raise SystemExit(f"Not found: {basic_file}\nRun main.py first, or pass the folder that contains "
                         "Results_Basic/ and Results_Advanced/.")
    cases = [make_case("Basic", read_numerical_dat(basic_file))]
    for method in ADVANCED_METHODS:
        method_file = results_root / "Results_Advanced" / method / "numerical.dat"
        if method_file.is_file():
            cases.append(make_case(method, read_numerical_dat(method_file)))
        else:
            print(f"[note] {method_file} not found; method skipped", flush=True)

    lhr = (dms_to_deg(51, 28, 39, "N"), dms_to_deg(0, 27, 41, "W"))
    bos = (dms_to_deg(42, 21, 47, "N"), dms_to_deg(71, 0, 23, "W"))
    ask = SEATS * great_circle_km(lhr, bos) * FLIGHTS_PER_YEAR      # available seat-km per year

    res = assess(cases, vsl=VSL_USD, scc=SCC_USD_PER_TONNE, ask=ask, price_usd_bbl=price_usd_bbl)
    write_outputs(res, results_root / "SAF_Assessment")

    for name, v in res.items():
        if name.startswith("_"):
            continue
        r = v["price_now"]
        print(f"SAF [{name}] benefit ${r['env_benefit']:,.0f} vs extra fuel ${r['extra_fuel_cost']:,.0f} "
              f"-> B/C {r['benefit_cost_ratio']:.3f} (jet ${price_usd_bbl:.2f}/bbl; "
              f"break-even ${r['breakeven_usd_bbl']:.1f}/bbl)", flush=True)
    print(f"Written to {results_root / 'SAF_Assessment'}", flush=True)


if __name__ == "__main__":
    main()
