"""Screening calculations for shield mass and effective dose.

The bundled material response curves are illustrative parameters, not measured
or validated particle-transport results. Use a transport solver for design.
"""

from dataclasses import dataclass
from math import exp, isfinite, log, pi
from statistics import NormalDist
from typing import Dict, Iterable, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq


@dataclass(frozen=True)
class ExposureSegment:
    """Unshielded effective dose-rate assumption for part of a resident's life."""

    duration_years: float
    effective_dose_rate_sv_per_year: float


@dataclass(frozen=True)
class ShieldMaterial:
    """Illustrative one-group dose-response curve for a shield material.

    The model is dose_ratio(x) = exp(-a*x) + f*(1-exp(-b*x)), where x is
    areal density in g/cm^2. The coefficients are screening assumptions only;
    this is not a substitute for particle transport.
    """

    name: str
    density_kg_per_m3: float
    primary_attenuation_per_g_cm2: float
    secondary_fraction: float
    secondary_buildup_per_g_cm2: float
    illustrative_only: bool = True

    def __post_init__(self):
        if not self.name:
            raise ValueError("Material name must not be empty.")
        if not isfinite(self.density_kg_per_m3) or self.density_kg_per_m3 <= 0:
            raise ValueError("Material density must be finite and positive.")
        if (not isfinite(self.primary_attenuation_per_g_cm2)
                or self.primary_attenuation_per_g_cm2 <= 0):
            raise ValueError("Primary attenuation coefficient must be positive.")
        if not isfinite(self.secondary_fraction) or self.secondary_fraction < 0:
            raise ValueError("Secondary fraction must be finite and nonnegative.")
        if (not isfinite(self.secondary_buildup_per_g_cm2)
                or self.secondary_buildup_per_g_cm2 <= 0):
            raise ValueError("Secondary buildup coefficient must be positive.")

    def dose_ratio(self, areal_density_kg_per_m2: float) -> float:
        """Return the screening dose ratio at an added areal density."""
        if not isfinite(areal_density_kg_per_m2) or areal_density_kg_per_m2 < 0:
            raise ValueError("Areal density must be finite and nonnegative.")
        x_g_per_cm2 = areal_density_kg_per_m2 / 10.0
        primary = exp(-self.primary_attenuation_per_g_cm2 * x_g_per_cm2)
        secondary = self.secondary_fraction * (
            1.0 - exp(-self.secondary_buildup_per_g_cm2 * x_g_per_cm2)
        )
        return primary + secondary


def illustrative_material_models() -> Tuple[ShieldMaterial, ...]:
    """Return explicitly nonvalidated curves for plotting/API exploration."""
    return (
        ShieldMaterial("Water (illustrative)", 1000.0, 0.035, 0.06, 0.08),
        ShieldMaterial("Polyethylene (illustrative)", 940.0, 0.040, 0.05, 0.08),
        ShieldMaterial("Aluminum (illustrative)", 2700.0, 0.025, 0.10, 0.06),
        ShieldMaterial("Regolith (illustrative)", 1800.0, 0.020, 0.12, 0.05),
    )


@dataclass(frozen=True)
class RadiationAssumptions:
    """Dose environment, lifetime, uncertainty, and full-enclosure geometry."""

    exposure_profile: Sequence[ExposureSegment]
    log_dose_rate_sigma: float
    lifetime_years: float = 80.0
    protection_percentile: float = 0.95
    cylinder_count: int = 2
    cylinder_radius_m: float = 3200.0
    cylinder_length_m: float = 16000.0

    def __post_init__(self):
        if not self.exposure_profile:
            raise ValueError("At least one exposure segment is required.")
        if not isfinite(self.lifetime_years) or self.lifetime_years <= 0:
            raise ValueError("Lifetime must be finite and positive.")
        if not isfinite(self.log_dose_rate_sigma) or self.log_dose_rate_sigma < 0:
            raise ValueError("Log dose-rate uncertainty must be finite and nonnegative.")
        if not 0.5 < self.protection_percentile < 1:
            raise ValueError("Protection percentile must be between 0.5 and 1.")
        if self.cylinder_count < 1:
            raise ValueError("Cylinder count must be a positive integer.")
        if self.cylinder_radius_m <= 0 or self.cylinder_length_m <= 0:
            raise ValueError("Cylinder dimensions must be positive.")
        for segment in self.exposure_profile:
            if not isfinite(segment.duration_years) or segment.duration_years <= 0:
                raise ValueError("Exposure durations must be finite and positive.")
            if (not isfinite(segment.effective_dose_rate_sv_per_year)
                    or segment.effective_dose_rate_sv_per_year < 0):
                raise ValueError("Dose rates must be finite and nonnegative.")
        duration = sum(segment.duration_years for segment in self.exposure_profile)
        if not np.isclose(duration, self.lifetime_years, rtol=0, atol=1e-6):
            raise ValueError(
                "Exposure durations must sum to the resident lifetime "
                f"({duration:g} != {self.lifetime_years:g} years)."
            )

    @property
    def full_enclosure_area_m2(self) -> float:
        """Outer cylindrical area including endcaps for every cylinder."""
        one_cylinder_area = 2.0 * pi * self.cylinder_radius_m * (
            self.cylinder_length_m + self.cylinder_radius_m
        )
        return self.cylinder_count * one_cylinder_area

    @property
    def unshielded_lifetime_dose_sv(self) -> float:
        """95th-percentile lifetime dose under shared lognormal uncertainty."""
        mean_dose = sum(
            segment.duration_years * segment.effective_dose_rate_sv_per_year
            for segment in self.exposure_profile
        )
        z_value = NormalDist().inv_cdf(self.protection_percentile)
        sigma = self.log_dose_rate_sigma
        percentile_factor = exp(z_value * sigma - 0.5 * sigma**2)
        return mean_dose * percentile_factor


@dataclass(frozen=True)
class ShieldingResult:
    """Minimum added full-enclosure shield mass for a target dose."""

    target_dose_sv: float
    required_mass_kg: Optional[float]
    required_areal_density_kg_per_m2: Optional[float]
    required_thickness_m: Optional[float]
    predicted_lifetime_dose_sv: Optional[float]


def _minimum_response(material: ShieldMaterial, max_areal_density_kg_per_m2: float):
    """Find the minimum screening response and where it occurs."""
    a = material.primary_attenuation_per_g_cm2
    b = material.secondary_buildup_per_g_cm2
    f = material.secondary_fraction
    max_x = max_areal_density_kg_per_m2 / 10.0
    candidates = [0.0, max_x]
    # The derivative has at most one zero for this two-exponential response.
    if f > 0 and not np.isclose(a, b):
        critical_x = log(a / (f * b)) / (a - b)
        if 0 < critical_x < max_x:
            candidates.append(critical_x)
    best_x = min(candidates, key=lambda x: material.dose_ratio(x * 10.0))
    return material.dose_ratio(best_x * 10.0), best_x


def required_shielding_mass(
        target_dose_sv: float,
        assumptions: RadiationAssumptions,
        material: ShieldMaterial,
        *,
        max_areal_density_kg_per_m2: float = 100000.0) -> ShieldingResult:
    """Calculate minimum shield mass for a target effective dose.

    Returns ``required_mass_kg=None`` when no added thickness up to the
    explicitly supplied search bound can meet the target. A target above the
    unshielded dose requires no added shield in this screening model.
    """
    if not isfinite(target_dose_sv) or target_dose_sv <= 0:
        raise ValueError("Target dose must be finite and positive.")
    if not isfinite(max_areal_density_kg_per_m2) or max_areal_density_kg_per_m2 <= 0:
        raise ValueError("Maximum areal density must be finite and positive.")

    unshielded_dose = assumptions.unshielded_lifetime_dose_sv
    if target_dose_sv >= unshielded_dose:
        return ShieldingResult(target_dose_sv, 0.0, 0.0, 0.0, unshielded_dose)

    target_ratio = target_dose_sv / unshielded_dose
    minimum_ratio, minimum_x = _minimum_response(
        material, max_areal_density_kg_per_m2
    )
    if target_ratio < minimum_ratio:
        return ShieldingResult(target_dose_sv, None, None, None, None)

    def residual(x_g_per_cm2):
        return material.dose_ratio(x_g_per_cm2 * 10.0) - target_ratio

    root = brentq(residual, 0.0, minimum_x)
    areal_density = root * 10.0
    mass = assumptions.full_enclosure_area_m2 * areal_density
    return ShieldingResult(
        target_dose_sv=target_dose_sv,
        required_mass_kg=mass,
        required_areal_density_kg_per_m2=areal_density,
        required_thickness_m=areal_density / material.density_kg_per_m3,
        predicted_lifetime_dose_sv=target_dose_sv,
    )


def required_shielding_mass_vs_target_dose(
        target_doses_sv: Iterable[float],
        assumptions: RadiationAssumptions,
        materials: Optional[Sequence[ShieldMaterial]] = None,
        *,
        max_areal_density_kg_per_m2: float = 100000.0):
    """Plot required full-enclosure shield mass against effective-dose target.

    Returns ``(figure, axes, results)`` where ``results`` maps each material
    name to its ordered list of :class:`ShieldingResult` values. Infeasible
    points are shown as crosses at the plot's lower y-limit.
    """
    targets = np.asarray(list(target_doses_sv), dtype=float)
    if targets.ndim != 1 or len(targets) == 0:
        raise ValueError("Provide at least one target dose.")
    if not np.all(np.isfinite(targets)) or np.any(targets <= 0):
        raise ValueError("Target doses must be finite and positive.")
    selected_materials = tuple(materials or illustrative_material_models())
    if not selected_materials:
        raise ValueError("At least one shield material is required.")
    names = [material.name for material in selected_materials]
    if len(set(names)) != len(names):
        raise ValueError("Shield material names must be unique.")

    ordered_targets = np.sort(targets)
    results: Dict[str, list] = {}
    figure, axes = plt.subplots()
    feasible_masses = []
    for material in selected_materials:
        material_results = [
            required_shielding_mass(
                float(target), assumptions, material,
                max_areal_density_kg_per_m2=max_areal_density_kg_per_m2,
            )
            for target in ordered_targets
        ]
        results[material.name] = material_results
        mass_values = [
            result.required_mass_kg if result.required_mass_kg is not None else np.nan
            for result in material_results
        ]
        axes.plot(ordered_targets, mass_values, marker='o', label=material.name)
        feasible_masses.extend(value for value in mass_values if np.isfinite(value))

    axes.set_xscale('log')
    axes.set_yscale('log')
    axes.set_xlabel('Target lifetime effective dose (Sv)')
    axes.set_ylabel('Required added shielding mass (kg)')
    axes.set_title('Illustrative shielding screening; not particle-transport validated')
    axes.grid(True, which='both', alpha=0.3)
    if feasible_masses:
        positive_masses = [value for value in feasible_masses if value > 0]
        lower = min(positive_masses) * 0.7 if positive_masses else 1.0
        upper = max(feasible_masses) * 1.4
        if upper <= lower:
            upper = lower * 10.0
        axes.set_ylim(lower, upper)
        for material in selected_materials:
            material_results = results[material.name]
            infeasible = [
                target for target, result in zip(ordered_targets, material_results)
                if result.required_mass_kg is None
            ]
            zero_mass = [
                target for target, result in zip(ordered_targets, material_results)
                if result.required_mass_kg == 0
            ]
            if infeasible:
                axes.scatter(
                    infeasible,
                    [lower] * len(infeasible),
                    marker='x',
                    label=f'{material.name}: infeasible',
                )
            if zero_mass:
                axes.scatter(
                    zero_mass,
                    [lower] * len(zero_mass),
                    marker='^',
                    label=f'{material.name}: no added shield',
                )
    else:
        axes.set_ylim(1.0, 10.0)
        for material in selected_materials:
            infeasible = [
                target for target, result in zip(ordered_targets, results[material.name])
                if result.required_mass_kg is None
            ]
            axes.scatter(
                infeasible,
                [1.0] * len(infeasible),
                marker='x',
                label=f'{material.name}: infeasible',
            )
    axes.legend()
    return figure, axes, results
