"""Fit interface roughness and linear thickness drift to measured reflectivity."""
from copy import copy
from dataclasses import dataclass

import numpy as np

from calculation import build_stack, neutron_reflectivity, xray_reflectivity


FIT_START_SIGMA = 3.0  # Å
FIT_START_PROFILE = (1.0, 0.0, 0.0)  # erf, lin, exp
DEFAULT_DRIFT_BOUND = 0.05  # % of nominal thickness per period
DRIFT_STEP = 0.015  # % per period, typical magnitude in the NiMo/C measurements
DRIFT_DECIMALS = 5


@dataclass
class FitResult:
    parameters: np.ndarray  # Rows: materials in order, followed by the substrate. Columns: σ, erf, lin, exp.
    initial_rms: float
    rms: float
    evaluations: int
    points: int
    status: str
    layer_sigmas: tuple[np.ndarray, ...] | None = None  # Individual σ by material and period, if fitted.
    thickness_drifts: tuple[float, ...] | None = None  # Signed % per period, by material, if fitted.


def fit_roughness(materials, N, ambient, substrate, interface, q, measured, *,
                  wavelength=None, polarization="s", background=0.0, logarithmic=True,
                  realizations=1, max_evaluations=600, individual=False, footprint=None, on_step=None,
                  fit_sigma=True, drift_mode="fixed", drift_bound=DEFAULT_DRIFT_BOUND):
    """Bounded coordinate search using the precision of the fit controls.

    Evaluate directly at the measured q values. A wavelength selects X-rays. The same
    interface seeds and nominal thicknesses are used at every evaluation. The model
    normalizes the three profile weights, as it does when drawing the plots. The substrate σ
    and one set of profile weights per medium are independent in both modes. Film σ is tied
    across all layers unless individual=True, which fits each present layer's upper boundary.
    When fitting roughness it starts from FIT_START_SIGMA and FIT_START_PROFILE. With fit_sigma=False
    all existing roughness settings are used as supplied. drift_mode="shared" or "individual" fits
    signed drift from zero, with the given absolute bound in % per period. "fixed" uses current drifts.
    footprint optionally gives the intercepted fraction at each supplied q, applied before background.
    on_step(evaluations, best_rms) may return False to finish with the best result so far.
    """
    q, measured = np.asarray(q, dtype=float), np.asarray(measured, dtype=float)
    if q.ndim != 1 or q.shape != measured.shape:
        raise ValueError("The measured curve must contain matching q and R arrays.")
    valid = np.isfinite(q) & np.isfinite(measured) & (q > 0)
    valid &= measured > 0 if logarithmic else measured >= 0
    if footprint is None:
        footprint = 1.0
    else:
        footprint = np.asarray(footprint, dtype=float)
        if footprint.shape != q.shape:
            raise ValueError("Footprint factors must match the measured q points.")
        footprint = footprint[valid]
        if not np.all(np.isfinite(footprint) & (footprint >= 0) & (footprint <= 1)):
            raise ValueError("Footprint factors must be between 0 and 1.")
    q, measured = q[valid], measured[valid]
    if q.size < 2:
        raise ValueError("The fit needs at least two valid measured points in the selected error scale.")
    if drift_mode not in ("fixed", "shared", "individual"):
        raise ValueError("Unknown thickness drift fit mode.")
    fit_drift = drift_mode != "fixed"
    if fit_drift and (N < 2 or not np.isfinite(drift_bound) or drift_bound <= 0):
        raise ValueError("Fitting thickness drift requires at least two periods and a positive drift bound.")
    if not (fit_sigma or fit_drift):
        raise ValueError("Select roughness or thickness drift to fit.")

    # Fit on copies. In individual mode each copy owns its σ array.
    materials = [copy(material) for material in materials]
    substrate = copy(substrate)
    media = [*materials, substrate]
    profiles = np.tile(FIT_START_PROFILE, (len(media), 1))
    profiles_end = profiles.size
    film_start = profiles_end + 1
    present_periods = [np.flatnonzero(material.thicknesses(N) > 0) for material in materials]
    layer_count = sum(periods.size for periods in present_periods)
    if not layer_count:
        raise ValueError("The fit needs at least one layer with positive thickness.")

    layer_ranges = []
    offset = film_start
    if fit_sigma:
        for material, periods in zip(materials, present_periods):
            material.individual_sigma = individual
            if individual:
                material.set_layer_sigmas(np.full(N, FIT_START_SIGMA))
                layer_ranges.append((periods, slice(offset, offset + periods.size)))
                offset += periods.size
    drift_start = (offset if individual else film_start + 1) if fit_sigma else 0
    drift_count = len(materials) if drift_mode == "individual" else int(fit_drift)

    interfaces = [copy(interface) for _ in range(realizations)]
    for offset, realization in enumerate(interfaces):
        realization.seed += offset

    quantity = "potential" if wavelength is None else "epsilon"
    floor = 1e-12
    expected = np.log10(np.maximum(measured, floor)) if logarithmic else measured

    def apply(parameters):
        if fit_sigma:
            substrate.sigma = float(parameters[profiles_end])
            for material, profile in zip(media, parameters[:profiles_end].reshape(profiles.shape)):
                material.profile = profile
            if individual:
                for material, (periods, indices) in zip(materials, layer_ranges):
                    material.layer_sigmas[periods] = parameters[indices]
            else:
                for material in materials:
                    material.sigma = float(parameters[film_start])
        if fit_drift:
            for material, slope in zip(materials, np.broadcast_to(parameters[drift_start:], (len(materials),))):
                material.thickness_drift = float(slope)

    def error(parameters):
        apply(parameters)
        model = np.zeros(q.size)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            for realization in interfaces:
                values, thicknesses, roughness = build_stack(materials, N, ambient, substrate, realization, quantity)
                if wavelength is None:
                    model += neutron_reflectivity(values, thicknesses, q, roughness)
                else:
                    model += xray_reflectivity(values, thicknesses, q, wavelength, polarization, roughness)
            model = (model / len(interfaces)) * footprint + background
            if not np.all(np.isfinite(model)):
                return float("inf")
            if logarithmic:
                model = np.log10(np.maximum(model, floor))
            return float(np.sqrt(np.mean((model - expected) ** 2)))

    best = np.zeros(drift_start + drift_count)
    if fit_sigma:
        best[:profiles_end] = profiles.ravel()
        best[profiles_end:drift_start] = FIT_START_SIGMA
    initial = best_rms = error(best)
    if not np.isfinite(initial):
        raise ValueError("The starting model gives a non-finite error at the measured q values.")
    evaluations = 1
    keep_going = on_step is None or on_step(evaluations, best_rms)
    lower = np.zeros(best.size)
    upper = np.full(best.size, 1.0)
    upper[profiles_end:drift_start] = 1000.0
    step = np.full(best.size, 0.25)
    step[profiles_end:drift_start] = np.maximum(1.0, 0.25 * best[profiles_end:drift_start])
    decimals = np.full(best.size, 2)
    if fit_drift:
        # A slope inside this bound leaves the nominal thickness positive even at the end periods.
        physical_bound = np.floor(198.0 / (N - 1) * 10**DRIFT_DECIMALS) / 10**DRIFT_DECIMALS
        bound = min(drift_bound, physical_bound)
        lower[drift_start:], upper[drift_start:] = -bound, bound
        step[drift_start:] = min(DRIFT_STEP, bound)
        decimals[drift_start:] = DRIFT_DECIMALS
    precision = 10.0 ** (-decimals)
    # In a joint fit, test drift during the first sweep even when there are many layer σ values.
    search_order = np.r_[np.arange(drift_start, best.size), np.arange(drift_start)]

    while keep_going and evaluations < max_evaluations and np.any(step):
        improved = False
        for index in search_order[step[search_order] > 0]:
            # Both directions start from the same accepted coordinate value.
            original = best[index]
            for direction in (1, -1):
                value = round(original + direction * step[index], int(decimals[index]))
                value = float(np.clip(value, lower[index], upper[index]))
                if value == original:
                    continue
                candidate = best.copy()
                candidate[index] = value
                candidate_rms = error(candidate)
                evaluations += 1
                if candidate_rms < best_rms:
                    best, best_rms = candidate, candidate_rms
                    improved = True
                keep_going = on_step is None or on_step(evaluations, best_rms)
                if not keep_going or evaluations >= max_evaluations:
                    break
            if not keep_going or evaluations >= max_evaluations:
                break
        if not improved:
            step = np.where(step > precision, np.maximum(step / 2, precision), 0.0)

    status = "stopped" if not keep_going else "limit" if evaluations >= max_evaluations else "converged"
    apply(best)
    rows = np.array([[material.sigma, *material.profile] for material in media])
    layer_sigmas = tuple(material.layer_sigmas for material in materials) if fit_sigma and individual else None
    thickness_drifts = tuple(material.thickness_drift for material in materials) if fit_drift else None
    return FitResult(rows, initial, best_rms, evaluations, q.size, status, layer_sigmas, thickness_drifts)
