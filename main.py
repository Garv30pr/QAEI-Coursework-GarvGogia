#!/usr/bin/env python3
"""
QAEI coursework pipeline (main.py)

Usage:
    python main.py path/to/data

`path/to/data` contains GC_Output/ and QAEI_Contrails/. Results are written next to the
data folder (its parent directory):

    Results_Basic/                  numerical.dat, Fuelburn.png, Ozone.png, PM.png
    Results_Advanced/<method>/      same files, one folder per advanced NOx method
    Results_Advanced/numerical.dat  copy of the primary advanced method (P3-T3 pyCycle)

Code order follows the four methodological sets, each with its Basic and then Advanced part:
    Set 1  Emissions    Basic: Breguet fuel, BFFM2 NOx/nvPM
                        Advanced: Poll-Schumann fuel; NOx by P3-T3 (off-design pyCycle),
                        BFFM2 and DLR per waypoint; nvPM by MEEM
    Set 2  Composition  Basic: scaled pre-computed GEOS-Chem response; Advanced: same method
    Set 3  Contrails    Basic: supplied pyContrails output;             Advanced: same method
    Set 4  Impact       Basic: exposure-response + VSL + SCC;           Advanced: same method
(The advanced method was chosen for Set 1 only, so Sets 2-4 are shared by both runs.)

Requirements: numpy, xarray, netCDF4, matplotlib, cartopy, pycontrails (course environment).
The P3-T3 method also needs openmdao + om-pycycle (pip install openmdao om-pycycle); if they are
missing it is skipped with a warning and all other results are still produced.

The SAF cost-benefit assessment is a separate script: saf_assessment.py.
"""

from __future__ import annotations

import math
import shutil
import sys
from pathlib import Path

import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr


# ---------------------------------------------------------------------------
# Global constants
# ---------------------------------------------------------------------------
SIM_NOX_KG_YR = 28.1e6          # spec App. B: GEOS-Chem run emits 28.1 Gg NOx per year (NO2 basis)
POPULATION_2024 = 8.2e9         # Tutorial 4 global population; the 2015 grid is scaled to this
ADULT_30PLUS_FRAC = 0.65        # Tutorial 4: P30+ = 0.65 x 8.2e9
SCC_USD_PER_TONNE = 226.0       # Tutorial 4: USD(2024) per tCO2e
NOX_GWP100_AS_N = 114.0         # Lee et al. (2021), per kg N

# pyCycle engine model (PW1100G-JM class geared turbofan). Values come from the Tutorial 1
# engine data card where available; component efficiencies and similar inputs are assumptions.
PY_CYCLE_OPR = 38.1             # data-card overall pressure ratio
PY_CYCLE_BPR = 11.6             # data-card bypass ratio
PY_CYCLE_EI_REF_G_KG = 28.88    # data-card take-off NOx EI (reference for the relative correlation)
PY_CYCLE_FF_REF_KG_S = 1.023    # take-off fuel flow per engine
PY_CYCLE_GEAR_RATIO = 3.0625    # EASA TCDS IM.E.093: NFAN = N1 / 3.0625
PY_CYCLE_GEAR_EFF = 0.98        # assumed gearbox efficiency
PY_CYCLE_PR_FAN = 1.45
PY_CYCLE_PR_LPC = 1.624
PY_CYCLE_PR_HPC = PY_CYCLE_OPR / (PY_CYCLE_PR_FAN * PY_CYCLE_PR_LPC)   # 16.18: product equals the OPR
PY_CYCLE_CORE_AIR_LBM_S = 105.0 # chosen so SLS thrust/fuel flow match the card
PY_CYCLE_TOTAL_AIR_LBM_S = PY_CYCLE_CORE_AIR_LBM_S * (1.0 + PY_CYCLE_BPR)
PY_CYCLE_HPT_COOLING_FRAC = 0.14
PY_CYCLE_ETA_FAN = 0.90
PY_CYCLE_ETA_LPC = 0.89
PY_CYCLE_ETA_HPC = 0.88
PY_CYCLE_ETA_HPT = 0.90
PY_CYCLE_ETA_LPT = 0.92
PY_CYCLE_DP_BURNER = 0.04
PY_CYCLE_T4_MAX_R = 3250.0      # turbine-entry temperature limit (degR), sanity check only
PY_CYCLE_HUMIDITY = True
PY_CYCLE_REFERENCE_MACH = 0.01  # near-static reference; avoids exact Mach 0 singularities
PY_CYCLE_LP_NMECH_RPM = 4666.1  # pyCycle HBTF example (TCDS max N1 is 10,047 rpm)
PY_CYCLE_HP_NMECH_RPM = 14705.7 # pyCycle HBTF example (TCDS max N2 is 22,300 rpm)


# ===========================================================================
# SET 1 - EMISSIONS: BASIC
# Breguet cruise fuel on a 200-waypoint great circle; BFFM2 NOx and nvPM at one cruise state.
# ===========================================================================


def dms_to_deg(deg: float, minutes: float, seconds: float, direction: str) -> float:
    """Convert degrees, minutes, seconds with N/S/E/W direction to signed decimal degrees."""
    val = deg + minutes / 60.0 + seconds / 3600.0
    if direction.upper() in ("S", "W"):
        val = -val
    return val


def cruise_mission(origin: tuple, destination: tuple, mach: float, altitude_m: float = 11000.0):
    """
    Compute great-circle distance (km), cruise speed (m/s), and cruise flight time (s and h)
    between two (lat_deg, lon_deg) tuples.
    """
    r_earth_km = 6371.0
    lat1, lon1 = math.radians(origin[0]), math.radians(origin[1])
    lat2, lon2 = math.radians(destination[0]), math.radians(destination[1])

    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a_hav = (
        math.sin(dlat / 2.0) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2.0) ** 2
    )
    central_angle = 2.0 * math.atan2(math.sqrt(a_hav), math.sqrt(max(0.0, 1.0 - a_hav)))
    distance_km = r_earth_km * central_angle

    if altitude_m >= 11000.0:
        temp_k = 216.65
    else:
        temp_k = 288.15 - 0.0065 * altitude_m

    gamma = 1.4
    r_gas = 287.05287
    speed_of_sound = math.sqrt(gamma * r_gas * temp_k)
    true_airspeed_m_s = mach * speed_of_sound

    flight_time_s = (distance_km * 1000.0) / true_airspeed_m_s
    flight_time_h = flight_time_s / 3600.0

    return {
        "distance_km": distance_km,
        "temp_k": temp_k,
        "speed_of_sound_m_s": speed_of_sound,
        "airspeed_m_s": true_airspeed_m_s,
        "flight_time_s": flight_time_s,
        "flight_time_h": flight_time_h,
    }


def cruise_fuel(
    l_over_d: float,
    distance_km: float,
    oew_kg: float,
    payload_kg: float,
    lhv_j_kg: float = 43.2e6,
    eta_overall: float = 0.35,
):
    """
    Estimate cruise fuel burn (kg) from m_empty = OEW + payload using:
        m_fuel = m_empty * (exp(c * D) - 1),   c = g / ((L/D) * LHV * eta_overall)
    """
    g0 = 9.80665
    distance_m = distance_km * 1000.0
    m_empty_kg = oew_kg + payload_kg

    c_coeff = g0 / (l_over_d * lhv_j_kg * eta_overall)
    fuel_burn_kg = m_empty_kg * (math.exp(c_coeff * distance_m) - 1.0)
    m_initial_kg = m_empty_kg + fuel_burn_kg

    return {
        "oew_kg": oew_kg,
        "payload_kg": payload_kg,
        "m_empty_kg": m_empty_kg,
        "fuel_burn_kg": fuel_burn_kg,
        "mass_initial_kg": m_initial_kg,
        "mass_final_kg": m_empty_kg,
    }


def calc_waypoints(start: tuple, end: tuple, n_points: int = 100, radius_km: float = 6371.0):
    """
    Return N evenly-spaced (lat_deg, lon_deg) waypoints along the spherical
    great-circle track from start to end, plus total distance (km) and step lengths (km).
    """
    if n_points < 2:
        raise ValueError("n_points must be at least 2 to include start and end.")

    lat1, lon1 = math.radians(start[0]), math.radians(start[1])
    lat2, lon2 = math.radians(end[0]), math.radians(end[1])

    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a_hav = (
        math.sin(dlat / 2.0) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2.0) ** 2
    )
    delta = 2.0 * math.atan2(math.sqrt(a_hav), math.sqrt(max(0.0, 1.0 - a_hav)))
    total_distance_km = radius_km * delta

    waypoints = []
    if delta < 1e-12:
        for _ in range(n_points):
            waypoints.append((float(start[0]), float(start[1])))
        step_distances_km = np.zeros(n_points - 1, dtype=float)
        return waypoints, total_distance_km, step_distances_km

    sin_delta = math.sin(delta)
    for k in range(n_points):
        f = k / (n_points - 1)
        a = math.sin((1.0 - f) * delta) / sin_delta
        b = math.sin(f * delta) / sin_delta

        x = a * math.cos(lat1) * math.cos(lon1) + b * math.cos(lat2) * math.cos(lon2)
        y = a * math.cos(lat1) * math.sin(lon1) + b * math.cos(lat2) * math.sin(lon2)
        z = a * math.sin(lat1) + b * math.sin(lat2)

        lat_k = math.atan2(z, math.sqrt(x * x + y * y))
        lon_k = math.atan2(y, x)
        waypoints.append((math.degrees(lat_k), math.degrees(lon_k)))

    step_distances_km = np.full(n_points - 1, total_distance_km / (n_points - 1), dtype=float)
    return waypoints, total_distance_km, step_distances_km


def build_basic_cruise_grid(
    origin: tuple,
    destination: tuple,
    cruise_fuel_kg: float,
    cruise_alt_m: float = 11000.0,
    n_waypoints: int = 200,
    max_alt_m: float = 15000.0,
) -> np.ndarray:
    """
    Distribute Basic Breguet cruise-only fuel equally over the requested
    waypoints, then accumulate waypoint fuel into the 1 deg x 1 deg x 100 m
    grid: (n_alt_bins, n_lat_bins, n_lon_bins).

    The 200-waypoint allocation is intentional: each waypoint receives
    cruise_fuel_kg / n_waypoints. The advanced Poll-Schumann model instead
    retains its individually calculated segment fuel burns.
    """
    lat_edges = np.arange(-90.0, 90.0 + 1.0, 1.0)
    lon_edges = np.arange(-180.0, 180.0 + 1.0, 1.0)
    alt_edges = np.arange(0.0, max_alt_m + 100.0, 100.0)

    grid_fuel_kg = np.zeros((len(alt_edges) - 1, len(lat_edges) - 1, len(lon_edges) - 1), dtype=float)
    waypoints, _, _ = calc_waypoints(origin, destination, n_points=n_waypoints)
    waypoint_fuel_kg = cruise_fuel_kg / max(len(waypoints), 1)
    alt_idx = int(np.clip(np.searchsorted(alt_edges, cruise_alt_m, side="right") - 1, 0, len(alt_edges) - 2))

    for lat, lon in waypoints:
        lon = ((lon + 180.0) % 360.0) - 180.0
        lat_idx = int(np.clip(np.searchsorted(lat_edges, lat, side="right") - 1, 0, len(lat_edges) - 2))
        lon_idx = int(np.clip(np.searchsorted(lon_edges, lon, side="right") - 1, 0, len(lon_edges) - 2))
        grid_fuel_kg[alt_idx, lat_idx, lon_idx] += waypoint_fuel_kg

    # Guard against accidental loss of fuel during spatial binning.
    if not np.isclose(float(np.sum(grid_fuel_kg)), float(cruise_fuel_kg), rtol=1e-10, atol=1e-8):
        raise RuntimeError("Basic Breguet waypoint grid does not conserve total cruise fuel burn")

    return grid_fuel_kg


def isa_atmosphere(altitude_m: float):
    """Return ISA temperature (K), pressure (Pa), and air density (kg/m^3) for altitude_m."""
    g0 = 9.80665
    r_gas = 287.05287
    t0 = 288.15
    p0 = 101325.0
    lapse = 0.0065
    h_trop = 11000.0

    if altitude_m <= h_trop:
        temp_k = t0 - lapse * altitude_m
        pressure_pa = p0 * ((temp_k / t0) ** (g0 / (r_gas * lapse)))
    else:
        temp_k = t0 - lapse * h_trop
        p_trop = p0 * ((temp_k / t0) ** (g0 / (r_gas * lapse)))
        pressure_pa = p_trop * math.exp(-g0 * (altitude_m - h_trop) / (r_gas * temp_k))

    rho_kg_m3 = pressure_pa / (r_gas * temp_k)
    speed_of_sound_m_s = math.sqrt(1.4 * r_gas * temp_k)
    return {
        "temp_k": temp_k,
        "pressure_pa": pressure_pa,
        "rho_kg_m3": rho_kg_m3,
        "speed_of_sound_m_s": speed_of_sound_m_s,
    }


def NOx_EI(ei_vec, mach: float, temp_k: float, pressure_pa: float, fuel_flow_kg_s: float, q_spec_hum: float = 0.0):
    """
    Original basic BFFM2-style sea-level fuel-flow conversion and cruise NOx EI (g/kg).

    Kept as the baseline method for comparison with the segment-wise BFFM2
    and DLR implementations. This preserves the original reference fuel-flow
    points, interpolation, and optional humidity correction.
    """
    theta = temp_k / 288.15
    delta = pressure_pa / 101325.0

    mf_sl = fuel_flow_kg_s * (theta ** 3.8 / delta) * math.exp(0.2 * (mach ** 2))

    icao_ff = np.array([1.023, 0.839, 0.279, 0.099])
    ei_arr = np.asarray(ei_vec, dtype=float)

    clamped_ff = np.clip(mf_sl, np.min(icao_ff), np.max(icao_ff))
    log_ff_sorted = np.log(icao_ff[::-1])
    log_ei_sorted = np.log(ei_arr[::-1])
    ei_sl = math.exp(float(np.interp(math.log(clamped_ff), log_ff_sorted, log_ei_sorted)))

    humidity_corr = math.exp(-19.0 * (q_spec_hum - 0.0063)) if q_spec_hum > 0.0 else 1.0
    ei_cruise = ei_sl * math.sqrt((delta ** 1.02) / (theta ** 3.3)) * humidity_corr

    return {
        "mf_sl_kg_s": mf_sl,
        "ei_sl_g_kg": ei_sl,
        "ei_cruise_g_kg": ei_cruise,
    }


def nvPM_EI_legacy(
    ei_mat,
    mach: float,
    temp_k: float,
    pressure_pa: float,
    fuel_flow_kg_s: float,
    thrust_ratio_f_f00: float = 0.25,
    ef_correction: float = 1.1,
):
    """Basic BFFM2-style log-fuel-flow estimator for nvPM mass and number EIs."""
    ei_mat = np.asarray(ei_mat, dtype=float)
    icao_ff = np.array([1.023, 0.839, 0.279, 0.099])
    theta = temp_k / 288.15
    delta = pressure_pa / 101325.0
    mf_sl = fuel_flow_kg_s * (theta ** 3.8 / delta) * math.exp(0.2 * (mach ** 2))
    clamped_ff = np.clip(mf_sl, np.min(icao_ff), np.max(icao_ff))
    log_ff_sorted = np.log(icao_ff[::-1])
    ei_mass_sl = math.exp(
        float(np.interp(math.log(clamped_ff), log_ff_sorted, np.log(np.maximum(ei_mat[::-1, 0], 1e-6))))
    )
    ei_num_sl = math.exp(
        float(np.interp(math.log(clamped_ff), log_ff_sorted, np.log(np.maximum(ei_mat[::-1, 1], 1.0))))
    )
    alt_factor = ((delta ** 1.02) / (theta ** 3.3)) * ef_correction
    ei_mass_cruise = ei_mass_sl * alt_factor
    ei_num_cruise = ei_num_sl * alt_factor
    gmd_eep_nm = 12.91 + 0.264 * (thrust_ratio_f_f00 * 100.0)
    gsd_eep = 2.05
    return {
        "ei_nvpm_mass_mg_kg": ei_mass_cruise,
        "ei_nvpm_num_per_kg": ei_num_cruise,
        "gmd_eep_nm": gmd_eep_nm,
        "gsd_eep": gsd_eep,
    }


def cruise_emissions(
    cruise_fuel_kg: float,
    flight_time_s: float,
    nox_ei_g_kg: float,
    nvpm_mass_mg_kg: float,
    nvpm_num_per_kg: float,
    fuel_sulfur_content: float = 6e-4,
):
    """Compute total and mean-rate cruise emissions for CO2, H2O, SOx, NOx, and nvPM."""
    co2_kg = 3.16 * cruise_fuel_kg
    h2o_kg = 1.24 * cruise_fuel_kg

    so2_kg = 0.98 * fuel_sulfur_content * cruise_fuel_kg * (64.0 / 32.0)
    so4_kg = 0.02 * fuel_sulfur_content * cruise_fuel_kg * (96.0 / 32.0)

    nox_kg = (nox_ei_g_kg * cruise_fuel_kg) / 1000.0
    nvpm_mass_g = (nvpm_mass_mg_kg * cruise_fuel_kg) / 1000.0
    nvpm_num_total = nvpm_num_per_kg * cruise_fuel_kg

    return {
        "co2_kg": co2_kg,
        "h2o_kg": h2o_kg,
        "so2_kg": so2_kg,
        "so4_kg": so4_kg,
        "nox_kg": nox_kg,
        "nvpm_mass_g": nvpm_mass_g,
        "nvpm_num_total": nvpm_num_total,
        "co2_rate_kg_s": co2_kg / flight_time_s if flight_time_s > 0 else 0.0,
        "nox_rate_kg_s": nox_kg / flight_time_s if flight_time_s > 0 else 0.0,
    }


# ===========================================================================
# SET 1 - EMISSIONS: ADVANCED (a) fuel burn
# Poll-Schumann performance model (pycontrails PSFlight) on the same 200 waypoints.
# ===========================================================================


_PS_MODEL_CACHE: dict = {}


def _get_ps_model():
    """Return a cached pycontrails Poll-Schumann (PSFlight) model instance.

    pycontrails is part of the coursework's recommended conda environment
    (spec, Appendix A). There is deliberately NO silent fallback: falling back
    to a constant-L/D, constant-efficiency step would make the "advanced" model
    mathematically identical to the Breguet basic method again.
    """
    if "model" not in _PS_MODEL_CACHE:
        try:
            from pycontrails.models.ps_model import PSFlight
        except ImportError as exc:
            raise RuntimeError(
                "The Advanced fuel-burn model requires pycontrails (Poll-Schumann). "
                "Install it in the qaei environment: conda install -c conda-forge pycontrails"
            ) from exc
        _PS_MODEL_CACHE["model"] = PSFlight()
    return _PS_MODEL_CACHE["model"]


def poll_schumann_fuel_step(
    mass_kg: float,
    ds_m: float,
    mach: float,
    altitude_m: float,
    aircraft_type: str = "A21N",
    lhv_j_kg: float = 43.2e6,
    correct_fuel_flow: bool = True,
):
    """
    Poll-Schumann (Poll & Schumann 2021, 2024) steady level-cruise performance
    at ONE waypoint, evaluated with the pycontrails reference implementation.

    At each waypoint the PS model computes, from the instantaneous aircraft
    mass, Mach number and ISA state:
        C_L   = 2 m g / (gamma p M^2 S)                    (lift coefficient)
        C_D   = C_D0(Re) + C_Dw(M, C_L) + induced(C_L, e)    (airframe drag)
        F     = m g C_D / C_L                               (thrust = drag, level)
        C_T   = F / (0.5 gamma p M^2 S)                     (thrust coefficient)
        eta   = eta(M, C_T)                                 (overall efficiency)
        mdot_f = C_T * (0.5 gamma p M^2 S) * V / (eta * LHV)
    so both L/D and overall efficiency vary along the route. This is what
    distinguishes it from the Breguet basic method (constant L/D and eta).

    ds_m is the ground-track distance represented by this waypoint (m).
    Fuel flow and burn are for the whole aircraft (all engines).
    """
    g0 = 9.80665
    atm = isa_atmosphere(altitude_m)
    v_tas = mach * atm["speed_of_sound_m_s"]
    dt_s = ds_m / max(v_tas, 1.0)

    ps = _get_ps_model()
    perf = ps.calculate_aircraft_performance(
        aircraft_type=aircraft_type,
        altitude_ft=np.array([altitude_m / 0.3048]),
        air_temperature=np.array([atm["temp_k"]]),
        time=None,  # steady, level, unaccelerated cruise (theta = 0, dV/dt = 0)
        true_airspeed=np.array([v_tas]),
        aircraft_mass=np.array([float(mass_kg)]),
        engine_efficiency=None,
        fuel_flow=None,
        thrust=None,
        q_fuel=lhv_j_kg,
        correct_fuel_flow=correct_fuel_flow,
        engine_deterioration_factor=ps.params["engine_deterioration_factor"],
    )
    fuel_flow_kg_s = float(perf.fuel_flow[0])
    thrust_n = float(perf.thrust[0])
    return {
        "fuel_burn_kg": fuel_flow_kg_s * dt_s,
        "fuel_flow_kg_s": fuel_flow_kg_s,
        "airspeed_m_s": v_tas,
        "dt_s": dt_s,
        "temp_k": atm["temp_k"],
        "pressure_pa": atm["pressure_pa"],
        "thrust_n": thrust_n,
        "l_over_d": float(mass_kg) * g0 / max(thrust_n, 1e-9),
        "engine_efficiency": float(perf.engine_efficiency[0]),
    }


def grid_3d_mission(
    origin: tuple,
    destination: tuple,
    oew_kg: float,
    payload_kg: float,
    mach: float = 0.78,
    cruise_alt_m: float = 11000.0,
    aircraft_type: str = "A21N",
    lhv_j_kg: float = 43.2e6,
    n_waypoints: int = 200,
    max_alt_m: float = 15000.0,
    n_mass_iter: int = 3,
):
    """
    Advanced (Poll-Schumann) cruise-only fuel model on the SAME 200 great-circle
    waypoints, grid and cruise definition as the Basic Breguet method.

    Like-for-like with Basic:
      * same waypoints from calc_waypoints(origin, destination, n_waypoints);
      * each waypoint represents the same track length, D / n_waypoints, so the
        Basic allocation (cruise_fuel / n_waypoints per waypoint) and this one
        differ ONLY through the per-waypoint fuel physics;
      * same end-of-cruise mass, m_end = OEW + payload (Tutorial 1 Breguet
        definition). The mass history is integrated BACKWARDS from the
        destination: m_k = m_(k+1) + dm_k. The PS model is NOT seeded with a
        Breguet-derived take-off mass.
    Fuel at each waypoint is evaluated at the mid-interval mass (iterated).
    """
    lat_edges = np.arange(-90.0, 90.0 + 1.0, 1.0)
    lon_edges = np.arange(-180.0, 180.0 + 1.0, 1.0)
    alt_edges = np.arange(0.0, max_alt_m + 100.0, 100.0)
    grid_fuel_kg = np.zeros((len(alt_edges) - 1, len(lat_edges) - 1, len(lon_edges) - 1), dtype=float)

    waypoints, total_dist_km, _ = calc_waypoints(origin, destination, n_points=n_waypoints)
    n_wp = len(waypoints)
    ds_m = total_dist_km * 1000.0 / n_wp  # equal track length per waypoint (as in Basic)

    m_end_kg = oew_kg + payload_kg
    alt_idx = int(np.clip(np.searchsorted(alt_edges, cruise_alt_m, side="right") - 1, 0, len(alt_edges) - 2))

    seg = {k: np.zeros(n_wp) for k in (
        "fuel", "ff", "dt", "alt", "temp", "pres", "mass", "ld", "eta", "thrust", "lat", "lon")}
    lat_idx_arr = np.zeros(n_wp, dtype=int)
    lon_idx_arr = np.zeros(n_wp, dtype=int)

    mass_after_kg = m_end_kg
    for k in range(n_wp - 1, -1, -1):
        dm_guess = 0.0
        for _ in range(max(int(n_mass_iter), 1)):
            step = poll_schumann_fuel_step(
                mass_kg=mass_after_kg + 0.5 * dm_guess,
                ds_m=ds_m,
                mach=mach,
                altitude_m=cruise_alt_m,
                aircraft_type=aircraft_type,
                lhv_j_kg=lhv_j_kg,
            )
            dm_guess = step["fuel_burn_kg"]
        dm_fuel = dm_guess
        mass_mid_kg = mass_after_kg + 0.5 * dm_fuel
        mass_after_kg += dm_fuel  # mass at the start of this waypoint interval

        lat, lon = waypoints[k]
        lon = ((lon + 180.0) % 360.0) - 180.0
        lat_idx = int(np.clip(np.searchsorted(lat_edges, lat, side="right") - 1, 0, len(lat_edges) - 2))
        lon_idx = int(np.clip(np.searchsorted(lon_edges, lon, side="right") - 1, 0, len(lon_edges) - 2))
        grid_fuel_kg[alt_idx, lat_idx, lon_idx] += dm_fuel

        seg["fuel"][k] = dm_fuel
        seg["ff"][k] = step["fuel_flow_kg_s"]
        seg["dt"][k] = step["dt_s"]
        seg["alt"][k] = cruise_alt_m
        seg["temp"][k] = step["temp_k"]
        seg["pres"][k] = step["pressure_pa"]
        seg["mass"][k] = mass_mid_kg
        seg["ld"][k] = step["l_over_d"]
        seg["eta"][k] = step["engine_efficiency"]
        seg["thrust"][k] = step["thrust_n"]
        seg["lat"][k] = lat
        seg["lon"][k] = lon
        lat_idx_arr[k] = lat_idx
        lon_idx_arr[k] = lon_idx

    total_fuel_kg = float(np.sum(seg["fuel"]))
    if not np.isclose(float(np.sum(grid_fuel_kg)), total_fuel_kg, rtol=1e-10, atol=1e-8):
        raise RuntimeError("Poll-Schumann waypoint grid does not conserve total cruise fuel burn")

    return {
        "total_fuel_kg": total_fuel_kg,
        "mass_start_kg": mass_after_kg,
        "mass_end_kg": m_end_kg,
        "total_time_h": float(np.sum(seg["dt"])) / 3600.0,
        "total_distance_km": total_dist_km,
        "grid_fuel_kg": grid_fuel_kg,
        "lat_edges": lat_edges,
        "lon_edges": lon_edges,
        "alt_edges": alt_edges,
        "waypoints": waypoints,
        # "segment_*" keys are kept so the downstream NOx code is unchanged;
        # each entry now corresponds to one of the 200 waypoints.
        "segment_fuel_burn_kg": seg["fuel"],
        "segment_fuel_flow_kg_s": seg["ff"],
        "segment_dt_s": seg["dt"],
        "segment_altitude_m": seg["alt"],
        "segment_temp_k": seg["temp"],
        "segment_pressure_pa": seg["pres"],
        "segment_mass_kg": seg["mass"],
        "segment_l_over_d": seg["ld"],
        "segment_engine_efficiency": seg["eta"],
        "segment_thrust_n": seg["thrust"],
        "segment_lat_deg": seg["lat"],
        "segment_lon_deg": seg["lon"],
        "segment_lat_idx": lat_idx_arr,
        "segment_lon_idx": lon_idx_arr,
        "segment_alt_idx": np.full(n_wp, alt_idx, dtype=int),
    }


def _cruise_only_mission(mission, cruise_alt_m=11000.0):
    """Filter the Poll-Schumann mission to level-cruise segments only.

    QAEI Set 1 requires cruise emissions. The source mission also contains
    climb/descent segments, so they are excluded from this pyCycle trial.
    """
    mask = np.isclose(mission["segment_altitude_m"], cruise_alt_m, atol=1e-6)
    if not np.any(mask):
        raise RuntimeError("No level-cruise segments found in Poll-Schumann mission")

    keys = [
        "segment_fuel_burn_kg", "segment_fuel_flow_kg_s", "segment_dt_s",
        "segment_altitude_m", "segment_temp_k", "segment_pressure_pa",
        "segment_lat_idx", "segment_lon_idx", "segment_alt_idx",
    ]
    keys += [key for key in (
        "segment_mass_kg", "segment_l_over_d", "segment_engine_efficiency",
        "segment_thrust_n", "segment_lat_deg", "segment_lon_deg",
    ) if key in mission]
    cruise = {key: mission[key][mask] for key in keys}
    cruise_grid_fuel = np.zeros_like(mission["grid_fuel_kg"])
    for burn, ai, li, oi in zip(
        cruise["segment_fuel_burn_kg"], cruise["segment_alt_idx"],
        cruise["segment_lat_idx"], cruise["segment_lon_idx"],
    ):
        cruise_grid_fuel[int(ai), int(li), int(oi)] += float(burn)
    cruise["grid_fuel_kg"] = cruise_grid_fuel
    cruise["lat_edges"] = mission["lat_edges"]
    cruise["lon_edges"] = mission["lon_edges"]
    cruise["alt_edges"] = mission["alt_edges"]
    cruise["total_fuel_kg"] = float(np.sum(cruise["segment_fuel_burn_kg"]))
    for key in ("mass_start_kg", "mass_end_kg", "waypoints", "total_distance_km"):
        if key in mission:
            cruise[key] = mission[key]
    return cruise


# ===========================================================================
# SET 1 - EMISSIONS: ADVANCED (b) NOx
# Three methods: BFFM2 and DLR per waypoint, and P3-T3 with an off-design pyCycle model.
# ===========================================================================


def _interp_loglog(fuel_flow_kg_s: float, reference_fuel_flow, reference_ei):
    """Piecewise log-log interpolation of reference EI against reference fuel flow."""
    ff = np.asarray(reference_fuel_flow, dtype=float)
    ei = np.asarray(reference_ei, dtype=float)
    valid = (ff > 0.0) & (ei > 0.0)
    ff, ei = ff[valid], ei[valid]
    order = np.argsort(ff)
    ff, ei = ff[order], ei[order]
    if len(ff) < 2:
        raise ValueError("At least two positive reference fuel-flow/EI points are required.")

    # Keep the method within the measured ICAO reference range; do not extrapolate.
    ff_query = float(np.clip(fuel_flow_kg_s, ff[0], ff[-1]))
    log_ei = np.interp(np.log(ff_query), np.log(ff), np.log(ei))
    return float(np.exp(log_ei))


def _specific_humidity_dlr(altitude_m: float) -> float:
    """DLR standard altitude-dependent specific humidity; altitude input in metres."""
    altitude_ft = altitude_m * 3.280839895
    return 1.0e-3 * math.exp(-0.0001426 * (altitude_ft - 12900.0))


def NOx_EI_BFFM2(
    ei_vec,
    fuel_flow_vec,
    mach: float,
    temp_k: float,
    pressure_pa: float,
    fuel_flow_kg_s: float,
    altitude_m: float = 0.0,
    q_spec_hum: float | None = None,
):
    """
    BFFM2 segment NOx EI (g NOx/kg fuel).

    fuel_flow_vec and ei_vec are ICAO LTO values ordered:
    Take-off, climb-out, approach, idle. Fuel flow is per engine.
    """
    theta = temp_k / 288.15
    delta = pressure_pa / 101325.0
    if theta <= 0.0 or delta <= 0.0:
        raise ValueError("Ambient temperature and pressure ratios must be positive.")

    # BFFM2 fuel-flow correction to sea-level static reference conditions.
    ff_ref = fuel_flow_kg_s * (theta ** 3.8 / delta) * math.exp(0.2 * mach ** 2)

    # BFFM2 installation corrections for ICAO reference fuel flows:
    # take-off, climb-out, approach, idle.
    installation_factors = np.array([1.010, 1.013, 1.020, 1.100], dtype=float)
    ff_lto = np.asarray(fuel_flow_vec, dtype=float) * installation_factors
    ei_lto = np.asarray(ei_vec, dtype=float)
    ei_ref = _interp_loglog(ff_ref, ff_lto, ei_lto)

    omega = _specific_humidity_dlr(altitude_m) if q_spec_hum is None else float(q_spec_hum)
    humidity_exponent = -19.0 * (omega - 0.00634)
    ei_flight = ei_ref * math.exp(humidity_exponent) * math.sqrt(
        (delta ** 1.02) / (theta ** 3.3)
    )
    return {
        "reference_fuel_flow_kg_s": ff_ref,
        "ei_reference_g_kg": ei_ref,
        "ei_flight_g_kg": ei_flight,
        "humidity_kg_kg": omega,
    }


def NOx_EI_DLR(
    ei_vec,
    fuel_flow_vec,
    mach: float,
    temp_k: float,
    pressure_pa: float,
    fuel_flow_kg_s: float,
    altitude_m: float,
    q_spec_hum: float | None = None,
):
    """
    DLR fuel-flow method segment NOx EI (g NOx/kg fuel).

    Uses total engine-inlet conditions to reduce fuel flow and the DLR
    pressure/temperature/humidity corrections to transpose EI to flight.
    ICAO LTO fuel-flow/EI data are ordered take-off, climb-out, approach, idle.
    """
    gamma = 1.4
    total_factor = 1.0 + 0.5 * (gamma - 1.0) * mach ** 2
    temp_total_k = temp_k * total_factor
    pressure_total_pa = pressure_pa * (total_factor ** (gamma / (gamma - 1.0)))

    theta_total = temp_total_k / 288.15
    delta_total = pressure_total_pa / 101325.0
    if theta_total <= 0.0 or delta_total <= 0.0:
        raise ValueError("Total temperature and pressure ratios must be positive.")

    # DLR reduced fuel flow.
    ff_reduced = fuel_flow_kg_s / (delta_total * math.sqrt(theta_total))
    ei_lto = np.asarray(ei_vec, dtype=float)
    ff_lto = np.asarray(fuel_flow_vec, dtype=float)
    ei_reduced = _interp_loglog(ff_reduced, ff_lto, ei_lto)

    omega = _specific_humidity_dlr(altitude_m) if q_spec_hum is None else float(q_spec_hum)
    humidity_exponent = -19.0 * (omega - 0.00634)
    ei_flight = ei_reduced * (delta_total ** 0.4) * (theta_total ** 3.0) * math.exp(humidity_exponent)

    return {
        "reduced_fuel_flow_kg_s": ff_reduced,
        "ei_reference_g_kg": ei_reduced,
        "ei_flight_g_kg": ei_flight,
        "humidity_kg_kg": omega,
        "total_temp_k": temp_total_k,
        "total_pressure_pa": pressure_total_pa,
    }


def calculate_segmentwise_nox(mission: dict, engine: dict, mach: float, n_engines: int):
    """Calculate segment-wise BFFM2 and DLR NOx for every Poll-Schumann segment."""
    fuel_burn = mission["segment_fuel_burn_kg"]
    fuel_flow_total = mission["segment_fuel_flow_kg_s"]
    altitude = mission["segment_altitude_m"]
    temp = mission["segment_temp_k"]
    pressure = mission["segment_pressure_pa"]
    lat_idx = mission["segment_lat_idx"]
    lon_idx = mission["segment_lon_idx"]
    alt_idx = mission["segment_alt_idx"]

    n_segments = len(fuel_burn)
    ei_bffm2 = np.zeros(n_segments, dtype=float)
    ei_dlr = np.zeros(n_segments, dtype=float)
    grid_bffm2_kg = np.zeros_like(mission["grid_fuel_kg"])
    grid_dlr_kg = np.zeros_like(mission["grid_fuel_kg"])

    for i in range(n_segments):
        # Poll-Schumann flow/burn is total aircraft fuel; ICAO engine data are per engine.
        ff_per_engine = fuel_flow_total[i] / max(int(n_engines), 1)
        bffm2 = NOx_EI_BFFM2(
            ei_vec=engine["nox_g_kg"],
            fuel_flow_vec=engine["fuel_flow_kg_s"],
            mach=mach,
            temp_k=temp[i],
            pressure_pa=pressure[i],
            fuel_flow_kg_s=ff_per_engine,
            altitude_m=altitude[i],
        )
        dlr = NOx_EI_DLR(
            ei_vec=engine["nox_g_kg"],
            fuel_flow_vec=engine["fuel_flow_kg_s"],
            mach=mach,
            temp_k=temp[i],
            pressure_pa=pressure[i],
            fuel_flow_kg_s=ff_per_engine,
            altitude_m=altitude[i],
        )
        ei_bffm2[i] = bffm2["ei_flight_g_kg"]
        ei_dlr[i] = dlr["ei_flight_g_kg"]

        grid_bffm2_kg[alt_idx[i], lat_idx[i], lon_idx[i]] += ei_bffm2[i] * fuel_burn[i] / 1000.0
        grid_dlr_kg[alt_idx[i], lat_idx[i], lon_idx[i]] += ei_dlr[i] * fuel_burn[i] / 1000.0

    total_fuel = float(np.sum(fuel_burn))
    total_bffm2_kg = float(np.sum(grid_bffm2_kg))
    total_dlr_kg = float(np.sum(grid_dlr_kg))
    weighted_ei_bffm2 = 1000.0 * total_bffm2_kg / total_fuel if total_fuel > 0.0 else 0.0
    weighted_ei_dlr = 1000.0 * total_dlr_kg / total_fuel if total_fuel > 0.0 else 0.0

    return {
        "ei_bffm2_g_kg": ei_bffm2,
        "ei_dlr_g_kg": ei_dlr,
        "grid_bffm2_kg": grid_bffm2_kg,
        "grid_dlr_kg": grid_dlr_kg,
        "total_bffm2_kg": total_bffm2_kg,
        "total_dlr_kg": total_dlr_kg,
        "weighted_ei_bffm2_g_kg": weighted_ei_bffm2,
        "weighted_ei_dlr_g_kg": weighted_ei_dlr,
    }



# --- P3-T3 method: off-design pyCycle ---------------------------------------
# pyCycle supplies the combustor-inlet state (T3, P3, ...); NOx follows from the relative
# correlation of Deidewig et al. (1996), anchored to the data-card take-off EI. A sea-level
# DESIGN point fixes the component maps and nozzle areas. At several cruise waypoints the
# OFF-DESIGN cycle is solved for the Poll-Schumann thrust, so T3 and P3 respond to throttle.
# The cycle is generic (assumed efficiencies, example maps), not calibrated to a PW1100G deck.

# Consistency checks on the configured engine numbers.
if abs(PY_CYCLE_TOTAL_AIR_LBM_S / (1.0 + PY_CYCLE_BPR) - PY_CYCLE_CORE_AIR_LBM_S) > 1e-8:
    raise ValueError("Configured total airflow, BPR and core airflow are inconsistent")
if abs(PY_CYCLE_PR_FAN * PY_CYCLE_PR_LPC * PY_CYCLE_PR_HPC - PY_CYCLE_OPR) > 0.05:
    raise ValueError("Configured component pressure-ratio product does not match OPR")


def _pycycle_offdesign_problem():
    """Multipoint pyCycle model: sea-level DESIGN point + one cruise off-design point (OD).

    Adapted from pyCycle's high_bypass_turbofan example. In the OD point pyCycle solves
    fuel-air ratio (thrust target), inlet airflow (core nozzle area), bypass ratio (bypass
    nozzle area) and both spool speeds (shaft power balance).
    """
    try:
        import openmdao.api as om
        import pycycle.api as pyc
    except ImportError as exc:
        raise RuntimeError(
            "pyCycle/OpenMDAO is not installed. In your qaei environment, "
            "install with: pip install openmdao om-pycycle"
        ) from exc

    class FanGearbox(om.ExplicitComponent):
        """Reflect fan speed/torque through a simple reduction gearbox."""

        def setup(self):
            self.add_input("LP_Nmech", val=PY_CYCLE_LP_NMECH_RPM, units="rpm")
            self.add_input("fan_trq", val=1.0, units="ft*lbf")
            self.add_output("FAN_Nmech", val=PY_CYCLE_LP_NMECH_RPM / PY_CYCLE_GEAR_RATIO, units="rpm")
            self.add_output("LP_trq", val=1.0, units="ft*lbf")
            self.declare_partials("*", "*", method="fd")

        def compute(self, inputs, outputs):
            outputs["FAN_Nmech"] = inputs["LP_Nmech"] / PY_CYCLE_GEAR_RATIO
            outputs["LP_trq"] = inputs["fan_trq"] / (PY_CYCLE_GEAR_RATIO * PY_CYCLE_GEAR_EFF)

    class GearedHBTF(pyc.Cycle):
        def setup(self):
            design = self.options["design"]
            self.options["thermo_method"] = "CEA"
            self.options["thermo_data"] = pyc.species_data.janaf

            self.add_subsystem("fc", pyc.FlightConditions())
            self.add_subsystem("inlet", pyc.Inlet())
            self.add_subsystem("fan", pyc.Compressor(map_data=pyc.FanMap, bleed_names=[], map_extrap=True))
            self.add_subsystem("splitter", pyc.Splitter())
            self.add_subsystem("byp_duct", pyc.Duct())
            self.add_subsystem("lpc", pyc.Compressor(map_data=pyc.LPCMap, map_extrap=True),
                               promotes_inputs=[("Nmech", "LP_Nmech")])
            self.add_subsystem("hpc", pyc.Compressor(map_data=pyc.HPCMap, bleed_names=["cool1"], map_extrap=True),
                               promotes_inputs=[("Nmech", "HP_Nmech")])
            self.add_subsystem("burner", pyc.Combustor(fuel_type="Jet-A(g)"))
            self.add_subsystem("hpt", pyc.Turbine(map_data=pyc.HPTMap, bleed_names=["cool1"], map_extrap=True),
                               promotes_inputs=[("Nmech", "HP_Nmech")])
            self.add_subsystem("lpt", pyc.Turbine(map_data=pyc.LPTMap, map_extrap=True),
                               promotes_inputs=[("Nmech", "LP_Nmech")])
            self.add_subsystem("duct13", pyc.Duct())
            self.add_subsystem("core_nozz", pyc.Nozzle(nozzType="CV", lossCoef="Cv"))
            self.add_subsystem("byp_nozz", pyc.Nozzle(nozzType="CV", lossCoef="Cv"))
            self.add_subsystem("gearbox", FanGearbox(), promotes_inputs=[("LP_Nmech", "LP_Nmech")])
            self.add_subsystem("lp_shaft", pyc.Shaft(num_ports=3), promotes_inputs=[("Nmech", "LP_Nmech")])
            self.add_subsystem("hp_shaft", pyc.Shaft(num_ports=2), promotes_inputs=[("Nmech", "HP_Nmech")])
            self.add_subsystem("perf", pyc.Performance(num_nozzles=2, num_burners=1))

            self.pyc_connect_flow("fc.Fl_O", "inlet.Fl_I", connect_w=not design)
            self.pyc_connect_flow("inlet.Fl_O", "fan.Fl_I")
            self.pyc_connect_flow("fan.Fl_O", "splitter.Fl_I")
            self.pyc_connect_flow("splitter.Fl_O1", "lpc.Fl_I")
            self.pyc_connect_flow("lpc.Fl_O", "hpc.Fl_I")
            self.pyc_connect_flow("hpc.Fl_O", "burner.Fl_I")
            self.pyc_connect_flow("burner.Fl_O", "hpt.Fl_I")
            self.pyc_connect_flow("hpt.Fl_O", "lpt.Fl_I")
            self.pyc_connect_flow("lpt.Fl_O", "duct13.Fl_I")
            self.pyc_connect_flow("duct13.Fl_O", "core_nozz.Fl_I")
            self.pyc_connect_flow("splitter.Fl_O2", "byp_duct.Fl_I")
            self.pyc_connect_flow("byp_duct.Fl_O", "byp_nozz.Fl_I")
            self.pyc_connect_flow("hpc.cool1", "hpt.cool1", connect_stat=False)

            self.connect("gearbox.FAN_Nmech", "fan.Nmech")
            self.connect("fan.trq", "gearbox.fan_trq")
            self.connect("gearbox.LP_trq", "lp_shaft.trq_0")
            self.connect("lpc.trq", "lp_shaft.trq_1")
            self.connect("lpt.trq", "lp_shaft.trq_2")
            self.connect("hpc.trq", "hp_shaft.trq_0")
            self.connect("hpt.trq", "hp_shaft.trq_1")
            self.connect("inlet.Fl_O:tot:P", "perf.Pt2")
            self.connect("hpc.Fl_O:tot:P", "perf.Pt3")
            self.connect("burner.Wfuel", "perf.Wfuel_0")
            self.connect("inlet.F_ram", "perf.ram_drag")
            self.connect("core_nozz.Fg", "perf.Fg_0")
            self.connect("byp_nozz.Fg", "perf.Fg_1")
            self.connect("fc.Fl_O:stat:P", "core_nozz.Ps_exhaust")
            self.connect("fc.Fl_O:stat:P", "byp_nozz.Ps_exhaust")

            bal = self.add_subsystem("balance", om.BalanceComp())
            if design:
                bal.add_balance("lpt_PR", val=4.0, lower=1.001, upper=12.0,
                                eq_units="hp", use_mult=True, mult_val=-1.0)
                self.connect("balance.lpt_PR", "lpt.PR")
                self.connect("lp_shaft.pwr_in_real", "balance.lhs:lpt_PR")
                self.connect("lp_shaft.pwr_out_real", "balance.rhs:lpt_PR")
                bal.add_balance("hpt_PR", val=3.0, lower=1.001, upper=8.0,
                                eq_units="hp", use_mult=True, mult_val=-1.0)
                self.connect("balance.hpt_PR", "hpt.PR")
                self.connect("hp_shaft.pwr_in_real", "balance.lhs:hpt_PR")
                self.connect("hp_shaft.pwr_out_real", "balance.rhs:hpt_PR")
                self.set_input_defaults("inlet.Fl_I:stat:W", val=PY_CYCLE_TOTAL_AIR_LBM_S, units="lbm/s")
                self.set_input_defaults("LP_Nmech", val=PY_CYCLE_LP_NMECH_RPM, units="rpm")
                self.set_input_defaults("HP_Nmech", val=PY_CYCLE_HP_NMECH_RPM, units="rpm")
                for name, value in {"inlet.MN": 0.45, "fan.MN": 0.4578, "splitter.MN1": 0.3104,
                                    "splitter.MN2": 0.4518, "lpc.MN": 0.3059, "hpc.MN": 0.2442,
                                    "burner.MN": 0.1025, "hpt.MN": 0.3650, "lpt.MN": 0.4127,
                                    "duct13.MN": 0.4463, "byp_duct.MN": 0.4589}.items():
                    self.set_input_defaults(name, val=value)
            else:
                bal.add_balance("FAR", val=0.02, lower=1e-4, eq_units="lbf")
                self.connect("balance.FAR", "burner.Fl_I:FAR")
                self.connect("perf.Fn", "balance.lhs:FAR")
                self.promotes("balance", inputs=[("rhs:FAR", "Fn_target")])
                bal.add_balance("W", units="lbm/s", lower=10.0, upper=3000.0, eq_units="inch**2")
                self.connect("balance.W", "fc.W")
                self.connect("core_nozz.Throat:stat:area", "balance.lhs:W")
                bal.add_balance("BPR", lower=2.0, upper=25.0, eq_units="inch**2")
                self.connect("balance.BPR", "splitter.BPR")
                self.connect("byp_nozz.Throat:stat:area", "balance.lhs:BPR")
                bal.add_balance("lp_Nmech", val=4500.0, units="rpm", lower=500.0,
                                eq_units="hp", use_mult=True, mult_val=-1.0)
                self.connect("balance.lp_Nmech", "LP_Nmech")
                self.connect("lp_shaft.pwr_in_real", "balance.lhs:lp_Nmech")
                self.connect("lp_shaft.pwr_out_real", "balance.rhs:lp_Nmech")
                bal.add_balance("hp_Nmech", val=14000.0, units="rpm", lower=500.0,
                                eq_units="hp", use_mult=True, mult_val=-1.0)
                self.connect("balance.hp_Nmech", "HP_Nmech")
                self.connect("hp_shaft.pwr_in_real", "balance.lhs:hp_Nmech")
                self.connect("hp_shaft.pwr_out_real", "balance.rhs:hp_Nmech")

            newton = self.nonlinear_solver = om.NewtonSolver()
            newton.options["atol"] = 1e-8
            newton.options["rtol"] = 1e-99
            newton.options["iprint"] = 0
            newton.options["maxiter"] = 50
            newton.options["solve_subsystems"] = True
            newton.options["max_sub_solves"] = 1000
            newton.options["reraise_child_analysiserror"] = False
            newton.linesearch = om.ArmijoGoldsteinLS()
            newton.linesearch.options["maxiter"] = 3
            newton.linesearch.options["rho"] = 0.75
            self.linear_solver = om.DirectSolver()
            super().setup()

    class MPGeared(pyc.MPCycle):
        def setup(self):
            self.pyc_add_pnt("DESIGN", GearedHBTF())
            self.pyc_add_cycle_param("burner.dPqP", PY_CYCLE_DP_BURNER)
            self.pyc_add_cycle_param("core_nozz.Cv", 0.9933)
            self.pyc_add_cycle_param("byp_nozz.Cv", 0.9939)
            self.pyc_add_cycle_param("duct13.dPqP", 0.0107)
            self.pyc_add_cycle_param("byp_duct.dPqP", 0.0149)
            self.pyc_add_cycle_param("hpc.cool1:frac_W", PY_CYCLE_HPT_COOLING_FRAC)
            self.pyc_add_cycle_param("hpc.cool1:frac_P", 1.0)
            self.pyc_add_cycle_param("hpc.cool1:frac_work", 0.5)
            self.pyc_add_cycle_param("hpt.cool1:frac_P", 1.0)

            self.pyc_add_pnt("OD", GearedHBTF(design=False))
            self.set_input_defaults("OD.fc.MN", 0.78)
            self.set_input_defaults("OD.fc.alt", 11000.0, units="m")
            self.set_input_defaults("OD.fc.dTs", 0.0, units="degR")

            self.pyc_use_default_des_od_conns()
            self.pyc_connect_des_od("core_nozz.Throat:stat:area", "balance.rhs:W")
            self.pyc_connect_des_od("byp_nozz.Throat:stat:area", "balance.rhs:BPR")
            super().setup()

    prob = om.Problem()
    prob.model = MPGeared()
    prob.setup()
    prob.set_val("DESIGN.fan.PR", PY_CYCLE_PR_FAN)
    prob.set_val("DESIGN.fan.eff", PY_CYCLE_ETA_FAN)
    prob.set_val("DESIGN.lpc.PR", PY_CYCLE_PR_LPC)
    prob.set_val("DESIGN.lpc.eff", PY_CYCLE_ETA_LPC)
    prob.set_val("DESIGN.hpc.PR", PY_CYCLE_PR_HPC)
    prob.set_val("DESIGN.hpc.eff", PY_CYCLE_ETA_HPC)
    prob.set_val("DESIGN.hpt.eff", PY_CYCLE_ETA_HPT)
    prob.set_val("DESIGN.lpt.eff", PY_CYCLE_ETA_LPT)
    prob.set_val("DESIGN.splitter.BPR", PY_CYCLE_BPR)
    prob.set_val("DESIGN.balance.lpt_PR", 4.0)
    prob.set_val("DESIGN.balance.hpt_PR", 3.0)
    prob.set_solver_print(level=-1)
    return prob


def _read_pycycle_point(prob, pt):
    """Read station 3/4 state, core airflow, fuel flow and net thrust from a solved pyCycle point."""
    def get(name, units=None):
        val = prob.get_val(f"{pt}.{name}", units=units) if units else prob.get_val(f"{pt}.{name}")
        return float(val[0])

    state = {
        "t3_k": get("hpc.Fl_O:tot:T", "K"),
        "p3_pa": get("hpc.Fl_O:tot:P", "Pa"),
        "t4_k": get("burner.Fl_O:tot:T", "K"),
        "w_air_kg_s": get("hpc.Fl_I:stat:W", "kg/s"),
        "fuel_flow_cycle_kg_s": get("burner.Wfuel", "kg/s"),
        "net_thrust_lbf": get("perf.Fn", "lbf"),
        "opr_cycle": get("perf.OPR"),
    }
    t4_limit_k = PY_CYCLE_T4_MAX_R * 5.0 / 9.0
    if state["t4_k"] > 1.01 * t4_limit_k:
        raise RuntimeError(f"pyCycle {pt}: Tt4 = {state['t4_k']:.0f} K exceeds the {t4_limit_k:.0f} K limit")
    return state


def _stoich_flame_temperature_k(t3_k, p3_pa):
    """Zahavi approximation quoted by Deidewig et al. (1996), Eq. (4.2).

    Pressure must be in bar. T3 is total compressor-exit temperature.
    """
    p3_bar = p3_pa / 1.0e5
    return 2281.0 * (
        p3_bar ** 0.009375
        + 0.000178 * p3_bar ** 0.055 * (t3_k - 298.0)
    )


def _icas_humidity_factor(altitude_m):
    """Deidewig et al. (1996), Eq. (4.24); altitude in feet."""
    altitude_ft = altitude_m * 3.280839895
    return math.exp(
        (6.29 - math.exp(-0.000143 * (altitude_ft - 12900.0))) / 53.2
    )


def nox_ei_icas_relative(ei_ref_g_kg, ref, flight, altitude_m,
                          use_humidity=PY_CYCLE_HUMIDITY):
    """Relative NOx EI correlation, Deidewig et al. (1996), Eq. (4.1).

    EI_F = EI_SL * exp(67500/Tlam_SL - 67500/Tlam_F)
           * (P3_F/P3_SL) * (Wair_SL/Wair_F) * (T3_SL/T3_F) * FH

    EI is in g NOx/kg fuel. Reference and flight conditions must be from
    the same engine-cycle model and per-engine core flow basis.
    """
    tlam_ref = _stoich_flame_temperature_k(ref["t3_k"], ref["p3_pa"])
    tlam_f = _stoich_flame_temperature_k(flight["t3_k"], flight["p3_pa"])
    if min(tlam_ref, tlam_f, ref["t3_k"], flight["t3_k"],
           ref["p3_pa"], flight["p3_pa"], ref["w_air_kg_s"],
           flight["w_air_kg_s"]) <= 0.0:
        raise ValueError("Non-positive pyCycle station condition in P3-T3 correlation")

    fh = _icas_humidity_factor(altitude_m) if use_humidity else 1.0
    factor = (
        math.exp(67500.0 / tlam_ref - 67500.0 / tlam_f)
        * (flight["p3_pa"] / ref["p3_pa"])
        * (ref["w_air_kg_s"] / flight["w_air_kg_s"])
        * (ref["t3_k"] / flight["t3_k"])
        * fh
    )
    return ei_ref_g_kg * factor


def pycycle_p3t3_nox_offdesign(mission, mach, n_engines=2, n_points=5,
                               reference_ei_g_kg=PY_CYCLE_EI_REF_G_KG,
                               reference_fuel_flow_kg_s=PY_CYCLE_FF_REF_KG_S,
                               reference_core_airflow_lbm_s=PY_CYCLE_CORE_AIR_LBM_S):
    """P3-T3 NOx with an off-design cycle thrust-matched to Poll-Schumann.

    The sea-level DESIGN point is the EI reference. At `n_points` waypoints from the start
    to the end of cruise, the off-design cycle is solved for the Poll-Schumann thrust per
    engine. The relative EI correlation is evaluated there, interpolated linearly to all
    waypoints and applied to each waypoint's own fuel burn.
    """
    if n_points < 2:
        raise ValueError("n_points must be >= 2 (start and end of cruise)")
    prob = _pycycle_offdesign_problem()

    w_air_ref = reference_core_airflow_lbm_s * 0.45359237
    burner_air_ref = w_air_ref * (1.0 - PY_CYCLE_HPT_COOLING_FRAC)
    prob.set_val("DESIGN.fc.alt", 0.0, units="m")
    prob.set_val("DESIGN.fc.MN", PY_CYCLE_REFERENCE_MACH)
    prob.set_val("DESIGN.inlet.Fl_I:stat:W",
                 reference_core_airflow_lbm_s * (1.0 + PY_CYCLE_BPR), units="lbm/s")
    prob.set_val("DESIGN.burner.Fl_I:FAR", reference_fuel_flow_kg_s / burner_air_ref)

    seg_fuel = np.asarray(mission["segment_fuel_burn_kg"], dtype=float)
    seg_dt = np.asarray(mission["segment_dt_s"], dtype=float)
    seg_alt = np.asarray(mission["segment_altitude_m"], dtype=float)
    seg_thrust_n = np.asarray(mission["segment_thrust_n"], dtype=float)
    n_wp = seg_fuel.size
    total_fuel_kg = float(seg_fuel.sum())
    if total_fuel_kg <= 0.0 or seg_dt.sum() <= 0.0:
        raise ValueError("Poll-Schumann mission must contain positive fuel burn and duration")
    ff_wp = seg_fuel / seg_dt / n_engines                      # per-engine fuel flow, kg/s
    idx = np.unique(np.round(np.linspace(0, n_wp - 1, n_points)).astype(int))

    # Initial guesses for the off-design balances (continuation from point to point afterwards).
    prob.set_val("OD.fc.MN", float(mach))
    prob.set_val("OD.fc.alt", float(seg_alt[0]), units="m")
    prob.set_val("OD.balance.FAR", 0.02)
    prob.set_val("OD.balance.W", 480.0, units="lbm/s")
    prob.set_val("OD.balance.BPR", PY_CYCLE_BPR)
    prob.set_val("OD.balance.lp_Nmech", 0.95 * PY_CYCLE_LP_NMECH_RPM, units="rpm")
    prob.set_val("OD.balance.hp_Nmech", 0.95 * PY_CYCLE_HP_NMECH_RPM, units="rpm")
    prob.set_val("OD.hpt.PR", 3.0)
    prob.set_val("OD.lpt.PR", 4.0)
    for comp in ("fan", "lpc", "hpc"):
        prob.set_val(f"OD.{comp}.map.RlineMap", 2.0)

    points, ei_pts, ref = [], [], None
    for k in idx:
        fn_target = seg_thrust_n[k] / n_engines / 4.448222     # N -> lbf per engine
        prob.set_val("OD.fc.alt", float(seg_alt[k]), units="m")
        prob.set_val("OD.Fn_target", fn_target, units="lbf")
        prob.run_model()
        if ref is None:
            ref = _read_pycycle_point(prob, "DESIGN")
            if abs(ref["fuel_flow_cycle_kg_s"] - reference_fuel_flow_kg_s) / reference_fuel_flow_kg_s > 0.05:
                raise RuntimeError("pyCycle design (sea-level) fuel flow differs from take-off flow by >5%.")
        fl = _read_pycycle_point(prob, "OD")
        ei = nox_ei_icas_relative(reference_ei_g_kg, ref, fl, float(seg_alt[k]))
        diff = (fl["fuel_flow_cycle_kg_s"] - ff_wp[k]) / ff_wp[k]
        points.append({
            "waypoint": int(k), "Fn_target_lbf": fn_target,
            "ps_fuel_flow_kg_s": ff_wp[k], "cycle_fuel_flow_kg_s": fl["fuel_flow_cycle_kg_s"],
            "fuel_flow_diff": diff, "T3_K": fl["t3_k"], "P3_bar": fl["p3_pa"] / 1e5,
            "T4_K": fl["t4_k"], "OPR": fl["opr_cycle"], "W_core_kg_s": fl["w_air_kg_s"],
            "EI_NOx_g_kg": ei,
        })
        ei_pts.append(ei)
        print("[pyCycle OD wp %3d] Fn=%.0f lbf T3=%.1f K P3=%.2f bar T4=%.0f K OPR=%.2f "
              "mf_cycle=%.4f mf_PS=%.4f (%+.1f%%) EI=%.3f g/kg"
              % (k, fn_target, fl["t3_k"], fl["p3_pa"] / 1e5, fl["t4_k"], fl["opr_cycle"],
                 fl["fuel_flow_cycle_kg_s"], ff_wp[k], 100.0 * diff, ei), flush=True)

    ei_wp = np.interp(np.arange(n_wp), idx, ei_pts)
    nox_wp_kg = seg_fuel * ei_wp / 1000.0
    total_nox_kg = float(nox_wp_kg.sum())
    grid_nox = np.zeros_like(np.asarray(mission["grid_fuel_kg"], dtype=float))
    np.add.at(grid_nox, (mission["segment_alt_idx"], mission["segment_lat_idx"],
                         mission["segment_lon_idx"]), nox_wp_kg)
    if not np.isclose(grid_nox.sum(), total_nox_kg, rtol=1e-10):
        raise RuntimeError("P3-T3 NOx grid does not conserve total NOx")

    return {
        "reference": ref,
        "grid_nox_kg": grid_nox,
        "total_nox_kg": total_nox_kg,
        "total_fuel_kg": total_fuel_kg,
        "fuel_weighted_ei_g_kg": total_nox_kg * 1000.0 / total_fuel_kg,
        "ei_per_waypoint_g_kg": ei_wp,
        "points": points,
    }



# ===========================================================================
# SET 1 - EMISSIONS: ADVANCED (c) nvPM
# MEEM (Ahrens et al., 2023) transposes ground-run nvPM data to the cruise state through T3.
# ===========================================================================


def _meem_isa_totals(altitude_m: float, mach: float, gamma: float = 1.4):
    """MEEM Step 1 ISA ambient and total temperature (K) and pressure (Pa) for altitude_m and Mach M."""
    h_ft = altitude_m * 3.280839895
    if h_ft < 36089.0:
        t_amb_k = 288.15 * (1.0 - h_ft / 145442.0)
        p_amb_pa = 101325.0 * ((1.0 - h_ft / 145442.0) ** 5.255876)
    else:
        t_amb_k = 288.15 * 0.751865
        p_amb_pa = 101325.0 * 0.223361 * math.exp(-(h_ft - 36089.0) / 20806.0)

    total_factor = 1.0 + 0.5 * (gamma - 1.0) * (mach ** 2)
    t_tot_k = t_amb_k * total_factor
    p_tot_pa = p_amb_pa * (total_factor ** (gamma / (gamma - 1.0)))

    return {
        "h_ft": h_ft,
        "t_amb_k": t_amb_k,
        "p_amb_pa": p_amb_pa,
        "t_tot_k": t_tot_k,
        "p_tot_pa": p_tot_pa,
    }


def _meem_interp_gr(
    thrust_ratio_gr: float,
    ei_lto_values,
    lto_thrust_ratios=None,
    peak_ei_value=None,
    peak_band: str | None = None,
):
    """MEEM Step 3: 4-point or 5-point linear interpolation of EI at Ground Reference thrust ratio F_GR/F00."""
    if lto_thrust_ratios is None:
        x_pts = [0.07, 0.30, 0.85, 1.00]
        y_pts = list(np.asarray(ei_lto_values, dtype=float))
    else:
        arr_x = np.asarray(lto_thrust_ratios, dtype=float)
        arr_y = np.asarray(ei_lto_values, dtype=float)
        idx = np.argsort(arr_x)
        x_pts = list(arr_x[idx])
        y_pts = list(arr_y[idx])

    if peak_ei_value is not None and peak_band in ("30_85", "85_100"):
        x_peak = 0.575 if peak_band == "30_85" else 0.925
        y_peak = float(peak_ei_value)
        if all(abs(x_peak - x_existing) > 1e-6 for x_existing in x_pts):
            x_pts.append(x_peak)
            y_pts.append(y_peak)
            combined = sorted(zip(x_pts, y_pts), key=lambda pair: pair[0])
            x_pts = [p[0] for p in combined]
            y_pts = [p[1] for p in combined]

    x_clamped = float(np.clip(thrust_ratio_gr, x_pts[0], x_pts[-1]))
    return float(np.interp(x_clamped, x_pts, y_pts))


def meem_nvpm_model(
    ei_mass_lto_mg_kg,
    ei_num_lto_per_kg,
    mach: float,
    altitude_m: float,
    opr_pi00: float = 47.0,
    flight_phase: str = "cruise",
    climb_alt_frac: float = 1.0,
    enrichment_factor: float = 1.1,
    gamma: float = 1.4,
    lto_thrust_ratios=None,
    peak_mass_mg_kg: float | None = None,
    peak_mass_band: str | None = None,
    peak_num_per_kg: float | None = None,
    peak_num_band: str | None = None,
    thrust_ratio_f_f00: float | None = None,
):
    """Exact MEEM (Ahrens et al., 2023, Steps 1-4) for nvPM mass (mg/kg) and number (#/kg) EIs."""
    phase = flight_phase.lower().strip()
    if phase == "climb":
        eta_comp = 0.88
        pi_alt = 0.85 + (1.15 - 0.85) * float(np.clip(climb_alt_frac, 0.0, 1.0))
    elif phase == "descent":
        eta_comp = 0.70
        pi_alt = 0.12
    else:
        eta_comp = 0.88
        pi_alt = 0.95

    isa = _meem_isa_totals(altitude_m=altitude_m, mach=mach, gamma=gamma)
    pr_alt = 1.0 + pi_alt * (opr_pi00 - 1.0)
    p3_alt_pa = isa["p_tot_pa"] * pr_alt

    exp_comp = (gamma - 1.0) / gamma
    tr_alt = 1.0 + (1.0 / eta_comp) * ((max(pr_alt, 1e-6) ** exp_comp) - 1.0)
    t3_alt_k = isa["t_tot_k"] * tr_alt

    t_amb_sl = 288.15
    p_amb_sl = 101325.0
    t3_gr_k = t3_alt_k
    pr_gr = max(1.0 + eta_comp * ((t3_gr_k / t_amb_sl) - 1.0), 1e-6) ** (1.0 / exp_comp)
    p3_gr_pa = p_amb_sl * pr_gr
    f_gr_over_f00 = ((p3_gr_pa / p_amb_sl) - 1.0) / max(opr_pi00 - 1.0, 1e-6)

    ei_mass_gr = _meem_interp_gr(
        thrust_ratio_gr=f_gr_over_f00,
        ei_lto_values=ei_mass_lto_mg_kg,
        lto_thrust_ratios=lto_thrust_ratios,
        peak_ei_value=peak_mass_mg_kg,
        peak_band=peak_mass_band,
    )
    ei_num_gr = _meem_interp_gr(
        thrust_ratio_gr=f_gr_over_f00,
        ei_lto_values=ei_num_lto_per_kg,
        lto_thrust_ratios=lto_thrust_ratios,
        peak_ei_value=peak_num_per_kg,
        peak_band=peak_num_band,
    )

    ef = float(enrichment_factor)
    p_ratio_3 = max(p3_alt_pa / max(p3_gr_pa, 1.0), 1e-9)
    ei_mass_alt = ei_mass_gr * (p_ratio_3 ** 1.35) * (ef ** 2.5)
    ei_num_alt = ei_mass_alt * (ei_num_gr / max(ei_mass_gr, 1e-30))

    thrust_for_gmd = f_gr_over_f00 if thrust_ratio_f_f00 is None else thrust_ratio_f_f00
    thrust_pct = float(np.clip(thrust_for_gmd * 100.0, 0.0, 100.0))
    gmd_eep_nm = 12.91 + 0.264 * thrust_pct
    gsd_eep = 2.05

    return {
        "p3_alt_pa": p3_alt_pa,
        "t3_alt_k": t3_alt_k,
        "p3_gr_pa": p3_gr_pa,
        "t3_gr_k": t3_gr_k,
        "f_gr_over_f00": f_gr_over_f00,
        "ei_nvpm_mass_gr_mg_kg": ei_mass_gr,
        "ei_nvpm_num_gr_per_kg": ei_num_gr,
        "ei_nvpm_mass_mg_kg": ei_mass_alt,
        "ei_nvpm_num_per_kg": ei_num_alt,
        "gmd_eep_nm": gmd_eep_nm,
        "gsd_eep": gsd_eep,
    }


# ===========================================================================
# SET 2 - COMPOSITION: BASIC 
# Pre-computed GEOS-Chem response (28.1 Gg NOx run) scaled linearly by the airline NOx emission.
# ===========================================================================


def composition_response(data_dir: Path, annual_nox_kg: float,
                         sim_nox_kg_yr: float = SIM_NOX_KG_YR,
                         baseline_filename: str = "base_data_v2.npz") -> dict:
    """Scale the supplied GEOS-Chem perturbation to the airline's annual NOx emission.

    Returns the global ozone burden change (Tg) and the surface ozone (ppbv) and PM2.5
    (ug m-3) changes on the cubed-sphere grid.
    """
    route = np.load(data_dir / "GC_Output" / "atlantic_data_v2.npz", allow_pickle=True)
    base = np.load(data_dir / "GC_Output" / baseline_filename, allow_pickle=True)
    scale_factor = annual_nox_kg / sim_nox_kg_yr

    delta_global_o3_kg = float(np.sum(
        np.asarray(route["mean_global_O3"], dtype=np.float64)
        - np.asarray(base["mean_global_O3"], dtype=np.float64)
    )) * scale_factor
    delta_sfc_o3_ppbv = (
        np.asarray(route["mean_sfc_O3"], dtype=np.float64)
        - np.asarray(base["mean_sfc_O3"], dtype=np.float64)
    ) * 1e9 * scale_factor                                    # mol/mol -> ppbv
    delta_sfc_pm_ugm3 = (
        np.asarray(route["mean_sfc_PM"], dtype=np.float64)
        - np.asarray(base["mean_sfc_PM"], dtype=np.float64)
    ) * scale_factor

    return {
        "scale_factor": scale_factor,
        "delta_global_o3_tg": delta_global_o3_kg / 1e9,
        "delta_sfc_o3_ppbv": delta_sfc_o3_ppbv,
        "delta_sfc_pm_ugm3": delta_sfc_pm_ugm3,
    }



# ===========================================================================
# SET 3 - CONTRAILS: BASIC 
# Supplied pyContrails energy forcing per flight, converted to tCO2e (Teoh et al., 2020).
# ===========================================================================


def _contrail_uncertainty(ef_chunks, ef_daily_j, flights_per_year, erf_over_rf,
                          a_earth_m2, sec_per_yr, agwp_co2_100, n_boot=5000, block=7):
    """95 % CI on annual contrail CO2e (weekly block bootstrap) and monthly statistics."""
    to_t = lambda ef_j: ef_j * flights_per_year * erf_over_rf / (a_earth_m2 * sec_per_yr * agwp_co2_100) / 1000.0
    rng = np.random.default_rng(0)
    blocks = [ef_daily_j[i:i + block] for i in range(0, ef_daily_j.size, block)]
    boots = np.array([
        np.concatenate([blocks[j] for j in rng.integers(0, len(blocks), len(blocks))]).mean()
        for _ in range(n_boot)
    ])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    monthly = [(float(np.mean(c)), 100.0 * float(np.mean(c < 0)), 100.0 * float(np.mean(c > 0)))
               for c in ef_chunks]
    return {"co2e_t_yr_ci_low": float(to_t(lo)), "co2e_t_yr_ci_high": float(to_t(hi)),
            "monthly_stats": monthly}


def write_contrail_uncertainty(path: Path, res: dict) -> None:
    """Extra (non-required) file: contrail uncertainty, kept out of numerical.dat."""
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"Contrail_CO2e_t_yr: {res['contrail_co2e_t_yr']:.6e}\n")
        f.write(f"Contrail_CO2e_t_yr_95CI_low: {res['co2e_t_yr_ci_low']:.6e}\n")
        f.write(f"Contrail_CO2e_t_yr_95CI_high: {res['co2e_t_yr_ci_high']:.6e}\n")
        for m, (mean, cool, warm) in enumerate(res["monthly_stats"], 1):
            f.write(f"Month_{m:02d}: mean_EF_J={mean:.4e} cooling_pct={cool:.1f} warming_pct={warm:.1f}\n")


def analyze_atlantic_contrails(contrail_dir: Path, flights_per_year: float = 730.0) -> dict:
    """Load ATLANTIC_01.npz .. ATLANTIC_12.npz and compute contrail climate & flight fractions."""
    atlantic_files = sorted(contrail_dir.glob("ATLANTIC_*.npz"))
    if not atlantic_files:
        raise FileNotFoundError(f"No ATLANTIC_*.npz files found in {contrail_dir}")

    ef_chunks = []
    distances_km = []
    for fpath in atlantic_files:
        data = np.load(fpath, allow_pickle=True)
        ef_chunks.append(np.asarray(data["ef"], dtype=np.float64).ravel())
        if "distance_in_km" in data:
            distances_km.append(float(np.asarray(data["distance_in_km"]).ravel()[0]))

    ef_daily_j = np.concatenate(ef_chunks)
    n_days = ef_daily_j.size
    if len(atlantic_files) != 12 or n_days != 365:
        print(f"WARNING: expected 12 contrail files / 365 days, found "
              f"{len(atlantic_files)} / {n_days}", file=sys.stderr)
    mean_ef_flight_j = float(np.mean(ef_daily_j))
    annual_ef_j = mean_ef_flight_j * float(flights_per_year)

    # Teoh et al. (2020) GWP100 conversion -> tCO2 eq
    erf_over_rf = 0.42
    a_earth_m2 = 5.10e14
    # AGWP_CO2,100 = 8.8e-14 W m^-2 yr kg^-1 already integrates over 100 years;
    # multiplying by seconds per YEAR converts it to J m^-2 kg^-1 (Tutorial 4).
    # (A previous version multiplied by seconds in 100 years -> 100x too small.)
    sec_per_yr = 365.0 * 24.0 * 3600.0
    agwp_co2_100 = 8.8e-14

    contrail_co2e_kg_yr = (annual_ef_j * erf_over_rf) / (a_earth_m2 * sec_per_yr * agwp_co2_100)
    contrail_co2e_t_yr = contrail_co2e_kg_yr / 1000.0

    pct_cooling = 100.0 * float(np.sum(ef_daily_j < 0.0)) / n_days
    pct_warming = 100.0 * float(np.sum(ef_daily_j > 0.0)) / n_days
    pct_no_contrail = 100.0 * float(np.sum(ef_daily_j == 0.0)) / n_days

    return {
        "n_files": len(atlantic_files),
        "n_days": n_days,
        "distance_km": float(np.mean(distances_km)) if distances_km else math.nan,
        "mean_ef_flight_j": mean_ef_flight_j,
        "annual_ef_j": annual_ef_j,
        "contrail_co2e_t_yr": contrail_co2e_t_yr,
        "pct_cooling": pct_cooling,
        "pct_warming": pct_warming,
        "pct_no_contrail": pct_no_contrail,
        **_contrail_uncertainty(ef_chunks, ef_daily_j, flights_per_year,
                                erf_over_rf, a_earth_m2, sec_per_yr, agwp_co2_100),
    }


# ===========================================================================
# SET 4 - IMPACT: BASIC a
# Exposure-response mortality, value of a statistical life (VSL), social cost of carbon (SCC).
# ===========================================================================


def load_population_grid(data_dir: Path) -> np.ndarray:
    """Load the 2015 population grid and scale it uniformly to the 2024 global population."""
    with xr.open_dataset(data_dir / "GC_Output" / "Population_2015_c48.nc") as ds:
        pop = np.squeeze(np.asarray(ds["pop"].values, dtype=np.float64))
    pop = pop * (POPULATION_2024 / np.nansum(pop))
    print(f"[check] population grid total = {np.nansum(pop):.4e} "
          f"(Tutorial 4 uses {POPULATION_2024:.1e} x {ADULT_30PLUS_FRAC} = P30+)", flush=True)
    return pop



def pm25_to_morts(
    delta_pm_ugm3: np.ndarray,
    pop_grid: np.ndarray,
    beta_pm_per_ugm3: float = math.log(1.01),  # Tutorial 4: RR = 1.01 per ug/m3
    y0_mort_rate: float = 0.007,
    adult_30plus_frac: float = 1.0,
) -> float:
    """Estimate annual mortalities from surface PM2.5 concentration change (ug/m^3)."""
    pop_eff = np.asarray(pop_grid, dtype=np.float64) * float(adult_30plus_frac)
    d_pm = np.asarray(delta_pm_ugm3, dtype=np.float64)
    return float(
        np.nansum(pop_eff * float(y0_mort_rate) * (1.0 - np.exp(-float(beta_pm_per_ugm3) * d_pm)))
    )


def o3_to_morts(
    delta_o3_ppbv: np.ndarray,
    pop_grid: np.ndarray,
    beta_o3_per_ppbv: float = math.log(1.14) / 10.0,
    y0_resp_mort_rate: float = 490e-6,
    adult_30plus_frac: float = 1.0,
) -> float:
    """Estimate annual respiratory mortalities from surface O3 mixing-ratio change (ppbv)."""
    pop_eff = np.asarray(pop_grid, dtype=np.float64) * float(adult_30plus_frac)
    d_o3 = np.asarray(delta_o3_ppbv, dtype=np.float64)
    return float(
        np.nansum(
            pop_eff * float(y0_resp_mort_rate) * (1.0 - np.exp(-float(beta_o3_per_ppbv) * d_o3))
        )
    )


def calc_us_vsl(
    gdp_pc_ratio: float,
    deflator_ratio: float,
    vsl_us_2006_usd: float = 7.4e6,
    epsilon_1: float = 0.7,
) -> float:
    """Translate US EPA 2006 VSL ($7.4M in USD_2006) to target year y."""
    return (
        float(vsl_us_2006_usd)
        * (float(gdp_pc_ratio) ** float(epsilon_1))
        * float(deflator_ratio)
    )


def deaths_to_usd(mortalities: float, vsl_usd: float) -> float:
    """Convert mortalities to monetary damages (USD) via VSL."""
    return float(mortalities) * float(vsl_usd)


def co2e_to_usd(co2e_tonnes: float, scc_usd_per_tonne: float = 226.0) -> float:
    """Convert climate impact (tCO2 eq) to monetary damages (USD) via SCC."""
    return float(co2e_tonnes) * float(scc_usd_per_tonne)


def calc_nox_co2e_kg(
    nox_kg_as_no2: float,
    gwp100_nox_as_n: float = 114.0,
) -> float:
    """
    Convert annual NOx emissions (kg NO2 basis) to kg CO2-eq using Lee et al. (2021) GWP100.
    Lee et al. (2021) reports GWP100 on a nitrogen mass basis (114 kg CO2e / kg N);
    multiplying by M_N / M_NO2 = 14 / 46 converts to kg CO2e / kg NO2 (~34.70).
    """
    gwp100_as_no2 = float(gwp100_nox_as_n) * (14.0 / 46.0)
    return float(nox_kg_as_no2) * gwp100_as_no2


def monetize_impacts(
    o3_morts: float,
    pm_morts: float,
    co2_kg: float,
    nox_co2e_kg: float = 0.0,
    contrail_co2e_tonnes: float = 0.0,
    vsl_usd: float = 17.0246e6,  # Tutorial 4 VSL_US,2024 (~$17.1M), see main()
    scc_usd_per_tonne: float = 226.0,
) -> dict:
    """Aggregate CO2e (tonnes) and break down climate and air-quality costs (USD) by species."""
    co2_t = float(co2_kg) / 1000.0
    nox_t = float(nox_co2e_kg) / 1000.0
    contrail_t = float(contrail_co2e_tonnes)
    co2_and_nox_t = co2_t + nox_t
    total_co2e_t = co2_and_nox_t + contrail_t

    co2_cost_usd = co2e_to_usd(co2_t, scc_usd_per_tonne=scc_usd_per_tonne)
    nox_cost_usd = co2e_to_usd(nox_t, scc_usd_per_tonne=scc_usd_per_tonne)
    contrail_cost_usd = co2e_to_usd(contrail_t, scc_usd_per_tonne=scc_usd_per_tonne)
    climate_cost_usd = co2_cost_usd + nox_cost_usd + contrail_cost_usd

    o3_cost_usd = deaths_to_usd(float(o3_morts), vsl_usd=vsl_usd)
    pm_cost_usd = deaths_to_usd(float(pm_morts), vsl_usd=vsl_usd)
    health_cost_usd = o3_cost_usd + pm_cost_usd

    return {
        "co2_tco2e": co2_t,
        "nox_tco2e": nox_t,
        "co2_and_nox_tco2e": co2_and_nox_t,
        "contrail_tco2e": contrail_t,
        "total_co2e_tonnes": total_co2e_t,
        "co2_cost_usd": co2_cost_usd,
        "nox_cost_usd": nox_cost_usd,
        "contrail_cost_usd": contrail_cost_usd,
        "climate_cost_usd": climate_cost_usd,
        "o3_cost_usd": o3_cost_usd,
        "pm_cost_usd": pm_cost_usd,
        "health_cost_usd": health_cost_usd,
        "total_cost_usd": health_cost_usd + climate_cost_usd,
    }


# ===========================================================================
# OUTPUTS - maps, diagnostics and results bundles
# ===========================================================================


def cell_area_km2_1deg(r_earth_km: float = 6371.0) -> np.ndarray:
    """Exact spherical area (km^2) of each 1 deg x 1 deg cell, shape (180, 1)."""
    lat_edges = np.radians(np.arange(-90.0, 91.0, 1.0))
    return (r_earth_km ** 2) * math.radians(1.0) * (np.sin(lat_edges[1:]) - np.sin(lat_edges[:-1]))[:, None]


def fuel_intensity_kg_km2(grid_fuel_kg_3d_flight: np.ndarray, flights_per_year: float) -> np.ndarray:
    """Annual fuel column per 1x1 deg cell divided by cell area (kg km^-2), shape (180, 360).

    Single shared implementation so Basic and Advanced maps use identical
    vertical summation, annual scaling and cell areas.
    """
    col_kg_yr = np.sum(np.asarray(grid_fuel_kg_3d_flight, dtype=np.float64), axis=0) * float(flights_per_year)
    return col_kg_yr / cell_area_km2_1deg()


def plot_fuelburn_map(intensity_kg_km2: np.ndarray, out_png: Path, vmax: float | None = None,
                      cbar_label: str = "Annual cruise fuel burned (kg km$^{-2}$)",
                      cmap: str = "YlOrRd", vmin: float = 0.0):
    """Plot a 1x1 deg global map with cartopy. Data are not modified; vmin/vmax only set colours."""
    lons_edges = np.arange(-180.0, 181.0, 1.0)
    lats_edges = np.arange(-90.0, 91.0, 1.0)
    data = np.ma.masked_equal(intensity_kg_km2, 0.0) if vmin >= 0.0 else intensity_kg_km2
    fig, ax = plt.subplots(1, 1, figsize=(9, 5), subplot_kw={"projection": ccrs.PlateCarree()})
    pmesh = ax.pcolormesh(lons_edges, lats_edges, data, transform=ccrs.PlateCarree(),
                          cmap=cmap, vmin=vmin, vmax=vmax, shading="flat")
    cb = plt.colorbar(pmesh, ax=ax, orientation="horizontal", pad=0.06)
    cb.set_label(cbar_label)
    ax.coastlines()
    ax.set_global()
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_cubed_sphere_map(grid_nc: Path, data_6x48x48: np.ndarray, cbar_label: str, out_png: Path) -> None:
    """Plot a field on the GEOS-Chem C48 cubed-sphere grid (six faces) with a symmetric colour scale."""
    with xr.open_dataset(grid_nc) as grid_ds:
        cs_lons = grid_ds["lon"].values
        cs_lats = grid_ds["lat"].values

    fig, ax = plt.subplots(1, 1, figsize=(9, 5), subplot_kw={"projection": ccrs.PlateCarree()})
    images = []
    clim = [np.inf, -np.inf]
    for face in range(6):
        im = ax.pcolormesh(cs_lons[face, ...], cs_lats[face, ...], data_6x48x48[face, ...],
                           transform=ccrs.PlateCarree())
        images.append(im)
        c0, c1 = im.get_clim()
        clim[0] = min(clim[0], c0)
        clim[1] = max(clim[1], c1)
    sym_max = max(abs(clim[0]), abs(clim[1])) or 1.0
    for im in images:
        im.set_cmap("RdBu_r")
        im.set_clim(-sym_max, sym_max)
    cb = plt.colorbar(images[0], ax=ax, orientation="horizontal", pad=0.06)
    cb.set_label(cbar_label)
    ax.coastlines()
    ax.set_global()
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)



def write_fuelburn_diagnostics(path: Path, basic_wp_fuel_kg, adv_wp_fuel_kg, basic_grid_3d, adv_grid_3d,
                               basic_intensity, adv_intensity, flights_per_year, adv_mission=None):
    """Write numerical evidence comparing the Basic and Advanced fuel-burn maps."""
    def stats(x):
        x = np.asarray(x, dtype=float)
        return f"min={x.min():.4f} max={x.max():.4f} mean={x.mean():.4f} std={x.std():.4f}"
    area = cell_area_km2_1deg()
    nz_b, nz_a = basic_intensity > 0, adv_intensity > 0
    union, common = nz_b | nz_a, nz_b & nz_a
    diff = adv_intensity - basic_intensity
    denom = np.maximum(np.abs(basic_intensity), 1e-30)
    with open(path, "w", encoding="utf-8") as f:
        for tag, wp, g3, inten, nz in (("Basic", basic_wp_fuel_kg, basic_grid_3d, basic_intensity, nz_b),
                                        ("Advanced", adv_wp_fuel_kg, adv_grid_3d, adv_intensity, nz_a)):
            f.write(f"[{tag}]\n")
            f.write(f"Cruise_fuel_per_flight_kg: {float(np.sum(wp)):.6f}\n")
            f.write(f"Waypoints: {len(wp)}\n")
            f.write(f"Waypoint_fuel_kg: {stats(wp)}\n")
            f.write(f"Grid_fuel_per_flight_kg: {float(np.sum(g3)):.6f}\n")
            f.write(f"Annual_fuel_from_intensity_x_area_kg: {float(np.sum(inten * area)):.6e}\n")
            f.write(f"Annual_fuel_expected_kg: {float(np.sum(wp)) * flights_per_year:.6e}\n")
            f.write(f"Nonzero_cells: {int(np.sum(nz))}\n")
            f.write(f"Intensity_nonzero_kg_km2: {stats(inten[nz])}\n\n")
        f.write("[Comparison]\n")
        f.write(f"Cells_union/common/basic_only/adv_only: {int(union.sum())}/{int(common.sum())}/"
                f"{int((nz_b & ~nz_a).sum())}/{int((nz_a & ~nz_b).sum())}\n")
        f.write(f"Max_abs_diff_kg_km2: {float(np.max(np.abs(diff))):.6f}\n")
        if common.any():
            f.write(f"Max_rel_diff_common_cells: {float(np.max(np.abs(diff[common]) / denom[common])):.6f}\n")
            f.write(f"Mean_ratio_adv_over_basic_common: {float(np.mean(adv_intensity[common] / basic_intensity[common])):.6f}\n")
        if union.sum() > 2:
            f.write(f"Correlation_union_cells: {float(np.corrcoef(basic_intensity[union], adv_intensity[union])[0, 1]):.6f}\n")
        f.write(f"Total_fuel_ratio_adv_over_basic: {float(np.sum(adv_wp_fuel_kg)) / float(np.sum(basic_wp_fuel_kg)):.6f}\n")
        if adv_mission is not None and "segment_l_over_d" in adv_mission:
            f.write(f"Adv_L_over_D: {stats(adv_mission['segment_l_over_d'])}\n")
            f.write(f"Adv_engine_efficiency: {stats(adv_mission['segment_engine_efficiency'])}\n")
            f.write(f"Adv_fuel_flow_kg_s: {stats(adv_mission['segment_fuel_flow_kg_s'])}\n")
            f.write(f"Adv_mass_start_end_kg: {adv_mission.get('mass_start_kg', float('nan')):.3f} / "
                    f"{adv_mission.get('mass_end_kg', float('nan')):.3f}\n")


def write_results_bundle(
    data_dir: Path,
    out_dir: Path,
    cruise_fuel_kg_flight: float,
    cruise_co2_kg_flight: float,
    cruise_nox_kg_flight: float,
    cruise_nvpm_num_flight: float,
    grid_fuel_kg_3d_flight: np.ndarray,
    contrail_res: dict,
    vsl_usd: float,
    flights_per_year: float = 730.0,
    fuel_plot_vmax: float | None = None,
) -> dict:
    """Run Sets 2-4 for one emissions case and write numerical.dat plus the three PNG maps."""
    out_dir.mkdir(parents=True, exist_ok=True)

    annual_cruise_fuel_kg = cruise_fuel_kg_flight * flights_per_year
    annual_cruise_co2_kg = cruise_co2_kg_flight * flights_per_year
    annual_cruise_nox_kg = cruise_nox_kg_flight * flights_per_year
    annual_cruise_nvpm_num = cruise_nvpm_num_flight * flights_per_year

    # Set 2: atmospheric response
    comp = composition_response(data_dir, annual_cruise_nox_kg)

    # Set 4: mortality, then monetisation
    pop = load_population_grid(data_dir)
    o3_mortalities = o3_to_morts(
        delta_o3_ppbv=comp["delta_sfc_o3_ppbv"], pop_grid=pop, adult_30plus_frac=ADULT_30PLUS_FRAC)
    pm_mortalities = pm25_to_morts(
        delta_pm_ugm3=comp["delta_sfc_pm_ugm3"], pop_grid=pop, adult_30plus_frac=ADULT_30PLUS_FRAC)
    nox_co2e_kg_yr = calc_nox_co2e_kg(nox_kg_as_no2=annual_cruise_nox_kg, gwp100_nox_as_n=NOX_GWP100_AS_N)
    mon = monetize_impacts(
        o3_morts=o3_mortalities,
        pm_morts=pm_mortalities,
        co2_kg=annual_cruise_co2_kg,
        nox_co2e_kg=nox_co2e_kg_yr,
        contrail_co2e_tonnes=float(contrail_res["contrail_co2e_t_yr"]),
        vsl_usd=vsl_usd,
        scc_usd_per_tonne=SCC_USD_PER_TONNE,
    )

    with open(out_dir / "numerical.dat", "w", encoding="utf-8") as f:
        f.write(f"Annual_cruise_fuel_burn_kg: {annual_cruise_fuel_kg:.6e}\n")
        f.write(f"Annual_cruise_CO2_kg: {annual_cruise_co2_kg:.6e}\n")
        f.write(f"Annual_cruise_NOx_kg: {annual_cruise_nox_kg:.6e}\n")
        f.write(f"Annual_cruise_nvPM_particles: {annual_cruise_nvpm_num:.6e}\n")
        f.write(f"Global_ozone_change_Tg: {comp['delta_global_o3_tg']:.6e}\n")
        f.write(f"Global_ozone_mortalities: {o3_mortalities:.6e}\n")
        f.write(f"Global_PM25_mortalities: {pm_mortalities:.6e}\n")
        f.write(f"Climate_impact_CO2_tCO2_eq: {mon['co2_tco2e']:.6e}\n")
        f.write(f"Climate_impact_NOx_tCO2_eq: {mon['nox_tco2e']:.6e}\n")
        f.write(f"Climate_impact_CO2_and_NOx_tCO2_eq: {mon['co2_and_nox_tco2e']:.6e}\n")
        f.write(f"Annual_contrail_EF_J: {contrail_res['annual_ef_j']:.6e}\n")
        f.write(f"Climate_impact_contrails_tCO2_eq: {contrail_res['contrail_co2e_t_yr']:.6e}\n")
        f.write(f"Fraction_flights_net_cooling_contrail_pct: {contrail_res['pct_cooling']:.2f}\n")
        f.write(f"Fraction_flights_net_warming_contrail_pct: {contrail_res['pct_warming']:.2f}\n")
        f.write(f"Fraction_flights_no_contrail_pct: {contrail_res['pct_no_contrail']:.2f}\n")
        f.write(f"Total_climate_impact_tCO2_eq: {mon['total_co2e_tonnes']:.6e}\n")
        f.write(f"Climate_cost_CO2_USD: {mon['co2_cost_usd']:.6e}\n")
        f.write(f"Climate_cost_NOx_USD: {mon['nox_cost_usd']:.6e}\n")
        f.write(f"Climate_cost_contrails_USD: {mon['contrail_cost_usd']:.6e}\n")
        f.write(f"Total_climate_cost_USD: {mon['climate_cost_usd']:.6e}\n")
        f.write(f"Air_quality_cost_O3_USD: {mon['o3_cost_usd']:.6e}\n")
        f.write(f"Air_quality_cost_PM25_USD: {mon['pm_cost_usd']:.6e}\n")
        f.write(f"Total_health_cost_USD: {mon['health_cost_usd']:.6e}\n")
        f.write(f"Total_monetized_impact_USD: {mon['total_cost_usd']:.6e}\n")

    grid_nc = data_dir / "GC_Output" / "c48_grid.nc4"
    plot_cubed_sphere_map(grid_nc, comp["delta_sfc_o3_ppbv"] * 1e3,
                          "Change in surface O3 mixing ratio (pptv)", out_dir / "Ozone.png")
    plot_cubed_sphere_map(grid_nc, comp["delta_sfc_pm_ugm3"] * 1e3,
                          "Change in surface PM2.5 concentration (ng m-3)", out_dir / "PM.png")
    fuel_intensity = fuel_intensity_kg_km2(grid_fuel_kg_3d_flight, flights_per_year)
    plot_fuelburn_map(fuel_intensity, out_dir / "Fuelburn.png", vmax=fuel_plot_vmax)

    return {
        "out_dir": out_dir,
        "scale_factor": comp["scale_factor"],
        "delta_global_o3_tg": comp["delta_global_o3_tg"],
        "o3_mortalities": o3_mortalities,
        "pm_mortalities": pm_mortalities,
        "monetization": mon,
    }



# ===========================================================================
# MAIN - Sets 1-4, Basic then Advanced
# ===========================================================================
def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python main.py <path/to/data>")
    data_dir = Path(sys.argv[1]).expanduser().resolve()
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")
    output_root = data_dir.parent          # results go next to the input data folder
    advanced_root = output_root / "Results_Advanced"

    # ---- Inputs (Tutorial 1 data cards) ----
    aircraft = {
        "model": "Airbus A321neo", "mtow_kg": 97.0e3, "fuel_cap_kg": 26.3e3, "mach": 0.78,
        "seats": 206, "l_over_d": 20.0, "n_engines": 2,
    }
    engine = {
        "model": "Pratt & Whitney PW1100G-JM",
        "fuel_flow_kg_s": np.array([1.023, 0.839, 0.279, 0.099]),     # take-off, climb-out, approach, idle
        "nox_g_kg": np.array([28.88, 22.01, 10.79, 5.74]),
        "nvpm_mg_kg": np.array([37.7, 31.4, 0.4, 2.7]),
        "nvpm_num_kg": np.array([3.12e14, 4.01e14, 4.07e13, 3.25e14]),
        "opr_pi00": 38.1,
    }
    load_factor = 0.80
    pax_mass_kg = 100.0
    cruise_alt_m = 11000.0
    cruise_pressure_pa = 22632.0           # ISA static pressure at 11 km
    flights_per_year = 730.0               # one daily round trip

    lhr = (dms_to_deg(51, 28, 39, "N"), dms_to_deg(0, 27, 41, "W"))
    bos = (dms_to_deg(42, 21, 47, "N"), dms_to_deg(71, 0, 23, "W"))
    payload_kg = aircraft["seats"] * load_factor * pax_mass_kg
    oew_kg = aircraft["mtow_kg"] - 100.0 * aircraft["seats"] - aircraft["fuel_cap_kg"]

    # =======================================================================
    # SET 1 - BASIC: Breguet fuel, BFFM2 NOx, BFFM2-type nvPM
    # =======================================================================
    mission_res = cruise_mission(lhr, bos, mach=aircraft["mach"], altitude_m=cruise_alt_m)
    fuel_basic_res = cruise_fuel(
        l_over_d=aircraft["l_over_d"], distance_km=mission_res["distance_km"],
        oew_kg=oew_kg, payload_kg=payload_kg,
    )
    grid_basic_3d = build_basic_cruise_grid(
        origin=lhr, destination=bos, cruise_fuel_kg=fuel_basic_res["fuel_burn_kg"],
        cruise_alt_m=cruise_alt_m,
    )
    ff_basic_per_engine = (
        fuel_basic_res["fuel_burn_kg"] / max(mission_res["flight_time_s"], 1.0)
    ) / aircraft["n_engines"]
    nox_basic_res = NOx_EI(
        engine["nox_g_kg"], mach=aircraft["mach"], temp_k=mission_res["temp_k"],
        pressure_pa=cruise_pressure_pa, fuel_flow_kg_s=ff_basic_per_engine,
    )
    nvpm_basic_res = nvPM_EI_legacy(
        ei_mat=np.column_stack([engine["nvpm_mg_kg"], engine["nvpm_num_kg"]]),
        mach=aircraft["mach"], temp_k=mission_res["temp_k"], pressure_pa=cruise_pressure_pa,
        fuel_flow_kg_s=ff_basic_per_engine, thrust_ratio_f_f00=0.25, ef_correction=1.1,
    )
    em_basic_res = cruise_emissions(
        cruise_fuel_kg=fuel_basic_res["fuel_burn_kg"], flight_time_s=mission_res["flight_time_s"],
        nox_ei_g_kg=nox_basic_res["ei_cruise_g_kg"],
        nvpm_mass_mg_kg=nvpm_basic_res["ei_nvpm_mass_mg_kg"],
        nvpm_num_per_kg=nvpm_basic_res["ei_nvpm_num_per_kg"],
    )

    # =======================================================================
    # SET 1 - ADVANCED: Poll-Schumann fuel; P3-T3 / BFFM2 / DLR NOx; MEEM nvPM
    # =======================================================================
    mission_adv_res = grid_3d_mission(
        origin=lhr, destination=bos, oew_kg=oew_kg, payload_kg=payload_kg,
        mach=aircraft["mach"], cruise_alt_m=cruise_alt_m,
        aircraft_type="A21N", n_waypoints=200,        # same 200 waypoints as Basic
    )
    cruise_adv_res = _cruise_only_mission(mission_adv_res, cruise_alt_m=cruise_alt_m)
    cruise_fuel_adv_kg = float(np.sum(cruise_adv_res["segment_fuel_burn_kg"]))
    cruise_time_adv_s = float(np.sum(cruise_adv_res["segment_dt_s"]))
    if cruise_fuel_adv_kg <= 0.0 or cruise_time_adv_s <= 0.0:
        raise RuntimeError("Poll-Schumann model returned no positive cruise-only fuel burn/time")

    segment_nox_res = calculate_segmentwise_nox(
        cruise_adv_res, engine=engine, mach=aircraft["mach"], n_engines=aircraft["n_engines"]
    )
    try:
        p3t3_nox_res = pycycle_p3t3_nox_offdesign(
            cruise_adv_res, mach=aircraft["mach"], n_engines=aircraft["n_engines"], n_points=5,
        )
    except Exception as exc:      # pyCycle missing or not converged: skip this method only
        print(f"[warning] P3-T3 (pyCycle) method skipped: {type(exc).__name__}: {exc}", flush=True)
        p3t3_nox_res = None

    adv_method_results = {}
    if p3t3_nox_res is not None:
        adv_method_results["P3T3_pyCycle"] = {
            "nox_kg": p3t3_nox_res["total_nox_kg"],
            "nox_ei_g_kg": p3t3_nox_res["fuel_weighted_ei_g_kg"],
            "grid_nox_kg": p3t3_nox_res["grid_nox_kg"],
        }
    adv_method_results["BFFM2_waypoint"] = {
        "nox_kg": segment_nox_res["total_bffm2_kg"],
        "nox_ei_g_kg": segment_nox_res["weighted_ei_bffm2_g_kg"],
        "grid_nox_kg": segment_nox_res["grid_bffm2_kg"],
    }
    adv_method_results["DLR_waypoint"] = {
        "nox_kg": segment_nox_res["total_dlr_kg"],
        "nox_ei_g_kg": segment_nox_res["weighted_ei_dlr_g_kg"],
        "grid_nox_kg": segment_nox_res["grid_dlr_kg"],
    }
    primary_method = next(iter(adv_method_results))   # P3-T3 if available, otherwise BFFM2

    nvpm_adv_res = meem_nvpm_model(
        ei_mass_lto_mg_kg=engine["nvpm_mg_kg"][::-1], ei_num_lto_per_kg=engine["nvpm_num_kg"][::-1],
        mach=aircraft["mach"], altitude_m=cruise_alt_m, opr_pi00=engine["opr_pi00"],
        flight_phase="cruise", enrichment_factor=1.1,
    )
    for method_res in adv_method_results.values():
        method_res["emissions"] = cruise_emissions(
            cruise_fuel_kg=cruise_fuel_adv_kg, flight_time_s=cruise_time_adv_s,
            nox_ei_g_kg=method_res["nox_ei_g_kg"],
            nvpm_mass_mg_kg=nvpm_adv_res["ei_nvpm_mass_mg_kg"],
            nvpm_num_per_kg=nvpm_adv_res["ei_nvpm_num_per_kg"],
        )

    # Common colour scale so Basic and Advanced fuel maps are directly comparable.
    basic_fuel_intensity = fuel_intensity_kg_km2(grid_basic_3d, flights_per_year)
    adv_fuel_intensity = fuel_intensity_kg_km2(cruise_adv_res["grid_fuel_kg"], flights_per_year)
    shared_vmax = float(max(np.max(basic_fuel_intensity), np.max(adv_fuel_intensity)))
    if not np.isfinite(shared_vmax) or shared_vmax <= 0.0:
        shared_vmax = 1.0

    # =======================================================================
    # SETS 2-4 - BASIC then ADVANCED (shared methods; inputs differ by emissions case)
    # =======================================================================
    contrail_res = analyze_atlantic_contrails(data_dir / "QAEI_Contrails", flights_per_year=flights_per_year)
    # Tutorial 4 VSL (~$17.0M). 1.86 is the nominal US GDP-per-capita ratio 2006->2024 and 1.49 the
    # GDP-deflator ratio; a strict real-GDP reading (1.25) would give ~$12.9M (sensitivity in report).
    vsl_2024 = calc_us_vsl(gdp_pc_ratio=1.86, deflator_ratio=1.49)

    basic_summary = write_results_bundle(
        data_dir=data_dir, out_dir=output_root / "Results_Basic",
        cruise_fuel_kg_flight=fuel_basic_res["fuel_burn_kg"], cruise_co2_kg_flight=em_basic_res["co2_kg"],
        cruise_nox_kg_flight=em_basic_res["nox_kg"], cruise_nvpm_num_flight=em_basic_res["nvpm_num_total"],
        grid_fuel_kg_3d_flight=grid_basic_3d, contrail_res=contrail_res, vsl_usd=vsl_2024,
        flights_per_year=flights_per_year, fuel_plot_vmax=shared_vmax,
    )
    adv_summaries = {}
    for name, method_res in adv_method_results.items():
        em = method_res["emissions"]
        adv_summaries[name] = write_results_bundle(
            data_dir=data_dir, out_dir=advanced_root / name,
            cruise_fuel_kg_flight=cruise_fuel_adv_kg, cruise_co2_kg_flight=em["co2_kg"],
            cruise_nox_kg_flight=em["nox_kg"], cruise_nvpm_num_flight=em["nvpm_num_total"],
            grid_fuel_kg_3d_flight=cruise_adv_res["grid_fuel_kg"], contrail_res=contrail_res,
            vsl_usd=vsl_2024, flights_per_year=flights_per_year, fuel_plot_vmax=shared_vmax,
        )

    # ---- Results_Advanced root: primary method files + method comparison ----
    for fname in ("numerical.dat", "Fuelburn.png", "Ozone.png", "PM.png"):
        shutil.copy2(advanced_root / primary_method / fname, advanced_root / fname)
    with open(advanced_root / "nox_method_comparison.dat", "w", encoding="utf-8") as f:
        f.write(f"# Advanced NOx methods compared (numerical.dat = {primary_method})\n")
        f.write(f"Annual_cruise_fuel_burn_kg: {cruise_fuel_adv_kg * flights_per_year:.6e}\n")
        for name, method_res in adv_method_results.items():
            summary = adv_summaries[name]
            f.write(f"\n[{name}]\n")
            f.write(f"Cruise_NOx_EI_g_kg: {method_res['nox_ei_g_kg']:.6f}\n")
            f.write(f"Annual_cruise_NOx_kg: {method_res['nox_kg'] * flights_per_year:.6e}\n")
            f.write(f"Global_ozone_change_Tg: {summary['delta_global_o3_tg']:.6e}\n")
            f.write(f"Global_ozone_mortalities: {summary['o3_mortalities']:.6e}\n")
            f.write(f"Global_PM25_mortalities: {summary['pm_mortalities']:.6e}\n")
            f.write(f"Total_monetized_impact_USD: {summary['monetization']['total_cost_usd']:.6e}\n")
    if p3t3_nox_res is not None:
        with open(advanced_root / "pycycle_offdesign_points.dat", "w", encoding="utf-8") as f:
            f.write("# Off-design pyCycle at cruise waypoints (thrust = Poll-Schumann thrust per engine)\n")
            for p in p3t3_nox_res["points"]:
                f.write(" ".join(f"{k}={v:.5g}" if isinstance(v, float) else f"{k}={v}"
                                 for k, v in p.items()) + "\n")

    # ---- Extra diagnostics: fuel-burn comparison and contrail uncertainty ----
    diff_intensity = adv_fuel_intensity - basic_fuel_intensity
    dmax = float(np.max(np.abs(diff_intensity))) or 1.0
    plot_fuelburn_map(
        diff_intensity, advanced_root / "Fuelburn_Advanced_minus_Basic.png",
        vmin=-dmax, vmax=dmax, cmap="RdBu_r",
        cbar_label="Advanced $-$ Basic annual cruise fuel (kg km$^{-2}$)",
    )
    write_fuelburn_diagnostics(
        advanced_root / "fuelburn_diagnostics.dat",
        basic_wp_fuel_kg=np.full(200, fuel_basic_res["fuel_burn_kg"] / 200.0),
        adv_wp_fuel_kg=cruise_adv_res["segment_fuel_burn_kg"],
        basic_grid_3d=grid_basic_3d, adv_grid_3d=cruise_adv_res["grid_fuel_kg"],
        basic_intensity=basic_fuel_intensity, adv_intensity=adv_fuel_intensity,
        flights_per_year=flights_per_year, adv_mission=cruise_adv_res,
    )
    write_contrail_uncertainty(output_root / "Results_Basic" / "contrail_uncertainty.dat", contrail_res)
    write_contrail_uncertainty(advanced_root / "contrail_uncertainty.dat", contrail_res)

    # ---- Summary ----
    print(f"=== Legacy Airline | {aircraft['model']} + {engine['model']} (LHR -> BOS) ===", flush=True)
    print(f"Basic    -> {basic_summary['out_dir']} | Total cost: "
          f"${basic_summary['monetization']['total_cost_usd']:,.2f}", flush=True)
    for name, summary in adv_summaries.items():
        print(f"Advanced ({name}) -> {summary['out_dir']} | Total cost: "
              f"${summary['monetization']['total_cost_usd']:,.2f}", flush=True)
    print(f"SAF assessment: python saf_assessment.py \"{output_root}\"", flush=True)


if __name__ == "__main__":
    main()

