"""Screening calculations for shield mass and effective dose.

The bundled material response curves are illustrative parameters, not measured
or validated particle-transport results. Use a transport solver for design.
"""

from dataclasses import dataclass
from math import exp, floor, isfinite, log, log10, pi
from statistics import NormalDist
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

from .radiation_data import DoseResponseTable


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


# --- Transport-backed shielding mass estimation (kept strictly separate) ---

DEFAULT_WATER_INVENTORY_KG = 27_006_000.0
DEFAULT_GROSS_REGOLITH_INVENTORY_KG = 1.28e11
DEFAULT_DISCOUNTED_REGOLITH_INVENTORY_KG = 1.28e10
DEFAULT_NOMINAL_TARGET_DOSE_SV = 1.0
DEFAULT_FALLBACK_TARGET_DOSE_SV = 2.0


def round_to_one_sig_fig(value: float) -> float:
    """Round a finite number to one significant figure."""
    if not isfinite(value):
        raise ValueError(f"Cannot round non-finite value {value!r}.")
    if value == 0.0:
        return 0.0
    exponent = int(floor(log10(abs(value))))
    return round(value, -exponent)


@dataclass(frozen=True)
class ProtectedZoneGeometry:
    """Coarse two-zone habitat geometry for concentrated passive shielding."""

    area_fraction: float = 0.10
    cylinder_count: int = 2
    cylinder_radius_m: float = 3200.0
    cylinder_length_m: float = 16000.0

    def __post_init__(self):
        if not isfinite(self.area_fraction) or not 0.0 < self.area_fraction <= 1.0:
            raise ValueError("area_fraction must lie in (0, 1].")
        if self.cylinder_count < 1:
            raise ValueError("cylinder_count must be a positive integer.")
        if (
            not isfinite(self.cylinder_radius_m)
            or self.cylinder_radius_m <= 0
            or not isfinite(self.cylinder_length_m)
            or self.cylinder_length_m <= 0
        ):
            raise ValueError("Cylinder dimensions must be finite and positive.")

    @property
    def full_enclosure_area_m2(self) -> float:
        """Outer cylindrical surface area including endcaps for all cylinders."""
        one_cylinder = 2.0 * pi * self.cylinder_radius_m * (
            self.cylinder_length_m + self.cylinder_radius_m
        )
        return self.cylinder_count * one_cylinder

    @property
    def protected_area_m2(self) -> float:
        """Surface area requiring continuous shielding around occupied zones."""
        return self.full_enclosure_area_m2 * self.area_fraction

    def areal_density_g_per_cm2(self, mass_kg: float) -> float:
        """Convert mass distributed over the protected area into g/cm^2."""
        if not isfinite(mass_kg) or mass_kg < 0:
            raise ValueError("mass_kg must be finite and nonnegative.")
        return (mass_kg / self.protected_area_m2) / 10.0

    def mass_kg_for_areal_density(self, areal_density_g_per_cm2: float) -> float:
        """Convert areal density in g/cm^2 over the protected area into kg."""
        if not isfinite(areal_density_g_per_cm2) or areal_density_g_per_cm2 < 0:
            raise ValueError("areal_density_g_per_cm2 must be finite and nonnegative.")
        return self.protected_area_m2 * areal_density_g_per_cm2 * 10.0


@dataclass(frozen=True)
class MaterialAllocation:
    """Tracks one existing ship material credited into the shield stack."""

    name: str
    available_mass_kg: float
    credited_mass_kg: float
    placement_note: str = ""

    def __post_init__(self):
        if not self.name.strip():
            raise ValueError("MaterialAllocation.name must not be empty.")
        if not isfinite(self.available_mass_kg) or self.available_mass_kg < 0:
            raise ValueError("available_mass_kg must be finite and nonnegative.")
        if not isfinite(self.credited_mass_kg) or self.credited_mass_kg < 0:
            raise ValueError("credited_mass_kg must be finite and nonnegative.")
        if self.credited_mass_kg > self.available_mass_kg:
            raise ValueError(
                f"Double-counting/over-allocation for {self.name!r}: "
                f"credited {self.credited_mass_kg:.3e} kg > "
                f"available {self.available_mass_kg:.3e} kg."
            )

    @property
    def uncredited_mass_kg(self) -> float:
        """Remaining inventory not credited to the passive shield path."""
        return self.available_mass_kg - self.credited_mass_kg

    @property
    def credited_fraction(self) -> float:
        """Fraction of available inventory placed in the shield path."""
        if self.available_mass_kg == 0.0:
            return 0.0
        return self.credited_mass_kg / self.available_mass_kg


@dataclass(frozen=True)
class CreditedMaterialInventory:
    """Collection of non-overlapping credited existing ship materials."""

    allocations: Tuple[MaterialAllocation, ...] = ()

    def __post_init__(self):
        names = [item.name.lower() for item in self.allocations]
        if len(set(names)) != len(names):
            raise ValueError(
                "Duplicate material names in CreditedMaterialInventory; "
                "refusing to double-count existing mass."
            )

    @property
    def total_credited_mass_kg(self) -> float:
        """Sum of all credited existing material masses placed in the shield path."""
        return sum(item.credited_mass_kg for item in self.allocations)

    def baseline_areal_density_g_per_cm2(self, geometry: ProtectedZoneGeometry) -> float:
        """Total areal density of credited material concentrated on the protected zone."""
        return geometry.areal_density_g_per_cm2(self.total_credited_mass_kg)


@dataclass(frozen=True)
class ActiveShieldingSensitivity:
    """Bounded, explicitly labeled active magnetic-shielding sensitivity scenario.

    Active hardware, power, cryogenics, and support mass are always kept
    separate from added passive shielding mass.
    """

    label: str
    justification_note: str
    rigidity_cutoff_gv: Optional[float] = None
    active_system_mass_kg: Optional[float] = None
    active_system_mass_included_in_passive: bool = False
    is_quantified_model: bool = False

    def __post_init__(self):
        if not self.label.strip():
            raise ValueError("ActiveShieldingSensitivity.label must not be empty.")
        if not self.justification_note.strip():
            raise ValueError(
                "ActiveShieldingSensitivity requires an explicit justification_note."
            )
        if self.active_system_mass_included_in_passive:
            raise ValueError(
                "Active system mass must be reported separately from added passive mass."
            )
        if self.rigidity_cutoff_gv is not None and (
            not isfinite(self.rigidity_cutoff_gv) or self.rigidity_cutoff_gv <= 0
        ):
            raise ValueError("rigidity_cutoff_gv must be finite and positive when provided.")
        if self.active_system_mass_kg is not None and (
            not isfinite(self.active_system_mass_kg) or self.active_system_mass_kg < 0
        ):
            raise ValueError("active_system_mass_kg must be finite and nonnegative.")


@dataclass(frozen=True)
class StackShieldingResult:
    """Result of solving added passive shield mass for a transport-backed stack."""

    table_name: str
    target_dose_sv: float
    lifetime_years: float
    geometry: ProtectedZoneGeometry
    baseline_areal_density_g_per_cm2: float
    credited_mass_kg: float
    baseline_lifetime_dose_sv: float
    required_added_areal_density_g_per_cm2: Optional[float]
    required_added_mass_kg: Optional[float]
    rounded_added_mass_kg: Optional[float]
    required_added_thickness_m: Optional[float]
    predicted_lifetime_dose_sv: Optional[float]
    dose_quantity_label: str
    is_proxy: bool
    active_shielding_applied: bool = False
    active_system_mass_included: bool = False
    notes: str = ""


def solve_added_passive_shield_mass(
    target_dose_sv: float,
    response_table: DoseResponseTable,
    geometry: ProtectedZoneGeometry,
    inventory: Optional[CreditedMaterialInventory] = None,
    *,
    lifetime_years: float = 80.0,
    require_non_illustrative: bool = True,
) -> StackShieldingResult:
    """Solve minimum added passive shield mass using a transport dose-response table.

    Existing credited material forms the baseline areal density inside the
    shield stack (``total_x = baseline_x + added_x``); it is never subtracted
    directly from dose. Scans every simulated segment in ascending order so
    non-monotonic curves return the true minimum feasible added mass.
    """
    if require_non_illustrative and response_table.metadata.illustrative_only:
        raise ValueError(
            f"Refusing to run transport-backed solver on illustrative table "
            f"{response_table.name!r}."
        )
    if not isfinite(target_dose_sv) or target_dose_sv <= 0:
        raise ValueError("target_dose_sv must be finite and positive.")
    if not isfinite(lifetime_years) or lifetime_years <= 0:
        raise ValueError("lifetime_years must be finite and positive.")

    credited = inventory or CreditedMaterialInventory()
    baseline_x = credited.baseline_areal_density_g_per_cm2(geometry)
    baseline_dose = response_table.lifetime_dose_sv(baseline_x, lifetime_years=lifetime_years)
    common = {
        "table_name": response_table.name,
        "target_dose_sv": target_dose_sv,
        "lifetime_years": lifetime_years,
        "geometry": geometry,
        "baseline_areal_density_g_per_cm2": baseline_x,
        "credited_mass_kg": credited.total_credited_mass_kg,
        "baseline_lifetime_dose_sv": baseline_dose,
        "dose_quantity_label": response_table.metadata.dose_quantity_label,
        "is_proxy": response_table.metadata.is_proxy,
        "active_shielding_applied": False,
        "active_system_mass_included": False,
    }

    if baseline_dose <= target_dose_sv:
        return StackShieldingResult(
            **common,
            required_added_areal_density_g_per_cm2=0.0,
            required_added_mass_kg=0.0,
            rounded_added_mass_kg=0.0,
            required_added_thickness_m=0.0,
            predicted_lifetime_dose_sv=baseline_dose,
            notes="Target already met by credited baseline material.",
        )

    xs = [
        float(x)
        for x in response_table.areal_densities_g_per_cm2
        if x > baseline_x
    ]
    grid_total_x = [baseline_x] + xs
    solution_total_x: Optional[float] = None
    for x0, x1 in zip(grid_total_x[:-1], grid_total_x[1:]):
        d0 = response_table.lifetime_dose_sv(x0, lifetime_years=lifetime_years)
        d1 = response_table.lifetime_dose_sv(x1, lifetime_years=lifetime_years)
        if d1 <= target_dose_sv < d0:
            if d1 == target_dose_sv:
                solution_total_x = x1
            else:
                solution_total_x = brentq(
                    lambda x: (
                        response_table.lifetime_dose_sv(x, lifetime_years=lifetime_years)
                        - target_dose_sv
                    ),
                    x0,
                    x1,
                )
            break

    if solution_total_x is None:
        return StackShieldingResult(
            **common,
            required_added_areal_density_g_per_cm2=None,
            required_added_mass_kg=None,
            rounded_added_mass_kg=None,
            required_added_thickness_m=None,
            predicted_lifetime_dose_sv=None,
            notes=(
                f"Target {target_dose_sv:g} Sv not reached within simulated stack "
                f"range [{response_table.min_areal_density_g_per_cm2:g}, "
                f"{response_table.max_areal_density_g_per_cm2:g}] g/cm^2."
            ),
        )

    added_x = max(0.0, solution_total_x - baseline_x)
    added_mass_kg = geometry.mass_kg_for_areal_density(added_x)
    added_areal_kg_m2 = added_x * 10.0
    thickness_m = added_areal_kg_m2 / response_table.added_material_density_kg_per_m3
    return StackShieldingResult(
        **common,
        required_added_areal_density_g_per_cm2=added_x,
        required_added_mass_kg=added_mass_kg,
        rounded_added_mass_kg=round_to_one_sig_fig(added_mass_kg),
        required_added_thickness_m=thickness_m,
        predicted_lifetime_dose_sv=response_table.lifetime_dose_sv(
            solution_total_x, lifetime_years=lifetime_years
        ),
        notes="Passive baseline only; active magnetic shielding excluded.",
    )


def solve_nominal_and_fallback(
    response_table: DoseResponseTable,
    geometry: ProtectedZoneGeometry,
    inventory: Optional[CreditedMaterialInventory] = None,
    *,
    nominal_target_sv: float = DEFAULT_NOMINAL_TARGET_DOSE_SV,
    fallback_target_sv: float = DEFAULT_FALLBACK_TARGET_DOSE_SV,
    lifetime_years: float = 80.0,
) -> Dict[str, StackShieldingResult]:
    """Evaluate both nominal (1 Sv) and fallback (2 Sv) 80-year dose targets."""
    return {
        "nominal": solve_added_passive_shield_mass(
            nominal_target_sv,
            response_table,
            geometry,
            inventory,
            lifetime_years=lifetime_years,
        ),
        "fallback": solve_added_passive_shield_mass(
            fallback_target_sv,
            response_table,
            geometry,
            inventory,
            lifetime_years=lifetime_years,
        ),
    }


@dataclass(frozen=True)
class MSLRADReference:
    """Published MSL RAD Mars-cruise reference (Zeitlin et al. 2013)."""

    reference: str = "Zeitlin et al. (2013), Science 340, 1080-1084"
    doi: str = "https://doi.org/10.1126/science.1235989"
    absorbed_dose_rate_mgy_per_day: float = 0.48
    dose_equivalent_rate_msv_per_day: float = 1.84
    dose_equivalent_uncertainty_msv_per_day: float = 0.33
    quality_factor: float = 3.82
    nominal_shielding_al_g_per_cm2: float = 18.0
    notes: str = (
        "Solar-modulated 2011-2012 Earth-Mars cruise inside ~16-20 g/cm^2 Al-equivalent "
        "spacecraft shielding; use only for order-of-magnitude validation."
    )


MSL_RAD_CRUISE_REFERENCE = MSLRADReference()


@dataclass(frozen=True)
class MSLRADCheckResult:
    """Order-of-magnitude comparison against MSL RAD cruise measurement."""

    simulated_msv_per_day: float
    measured_msv_per_day: float
    ratio_sim_to_measured: float
    within_order_of_magnitude: bool
    reference: str
    notes: str


def evaluate_msl_rad_check(
    simulated_dose_equivalent_rate_sv_per_year: float,
    *,
    reference: MSLRADReference = MSL_RAD_CRUISE_REFERENCE,
    max_factor: float = 3.0,
) -> MSLRADCheckResult:
    """Compare simulated cruise dose-equivalent rate against MSL RAD."""
    if (
        not isfinite(simulated_dose_equivalent_rate_sv_per_year)
        or simulated_dose_equivalent_rate_sv_per_year <= 0
    ):
        raise ValueError("Simulated dose-equivalent rate must be finite and positive.")
    if not isfinite(max_factor) or max_factor <= 1.0:
        raise ValueError("max_factor must be finite and > 1.0.")
    simulated_msv_per_day = simulated_dose_equivalent_rate_sv_per_year * 1000.0 / 365.25
    ratio = simulated_msv_per_day / reference.dose_equivalent_rate_msv_per_day
    ok = (1.0 / max_factor) <= ratio <= max_factor
    status = "Consistent within factor" if ok else "Large discrepancy; review inputs/transport"
    return MSLRADCheckResult(
        simulated_msv_per_day=simulated_msv_per_day,
        measured_msv_per_day=reference.dose_equivalent_rate_msv_per_day,
        ratio_sim_to_measured=ratio,
        within_order_of_magnitude=ok,
        reference=reference.reference,
        notes=f"{status} {max_factor:g}x. {reference.notes}",
    )


def plot_response_shielding_mass_vs_dose(
    target_doses_sv: Iterable[float],
    response_tables: Sequence[DoseResponseTable],
    geometry: ProtectedZoneGeometry,
    inventories: Optional[Sequence[CreditedMaterialInventory]] = None,
    *,
    lifetime_years: float = 80.0,
    nominal_target_sv: float = DEFAULT_NOMINAL_TARGET_DOSE_SV,
    fallback_target_sv: float = DEFAULT_FALLBACK_TARGET_DOSE_SV,
):
    """Plot added passive shield mass vs. 80-year dose for transport-backed tables only."""
    targets = np.sort(np.asarray(list(target_doses_sv), dtype=float))
    if targets.ndim != 1 or len(targets) == 0:
        raise ValueError("Provide at least one target dose.")
    if not np.all(np.isfinite(targets)) or np.any(targets <= 0):
        raise ValueError("Target doses must be finite and positive.")
    if not response_tables:
        raise ValueError("At least one DoseResponseTable is required.")
    for table in response_tables:
        if table.metadata.illustrative_only:
            raise ValueError(
                f"Table {table.name!r} is marked illustrative_only; refusing to plot it "
                "as a transport-backed result."
            )

    if inventories is None:
        inventory_list = [CreditedMaterialInventory()] * len(response_tables)
    elif len(inventories) == 1:
        inventory_list = list(inventories) * len(response_tables)
    elif len(inventories) == len(response_tables):
        inventory_list = list(inventories)
    else:
        raise ValueError("inventories must be None, length 1, or match response_tables length.")

    figure, axes = plt.subplots(figsize=(10, 6.5))
    results: Dict[str, List[StackShieldingResult]] = {}
    positive_masses: List[float] = []
    all_infeasible: List[Tuple[str, List[float]]] = []

    for table, inventory in zip(response_tables, inventory_list):
        curve_results = [
            solve_added_passive_shield_mass(
                float(target),
                table,
                geometry,
                inventory,
                lifetime_years=lifetime_years,
                require_non_illustrative=True,
            )
            for target in targets
        ]
        results[table.name] = curve_results
        masses = [
            r.required_added_mass_kg if r.required_added_mass_kg is not None else np.nan
            for r in curve_results
        ]
        linestyle = "--" if "conservative" in table.metadata.spectrum_envelope.lower() else "-"
        label = table.name
        axes.plot(targets, masses, linestyle=linestyle, marker="o", markersize=4, label=label)
        positive_masses.extend(
            r.required_added_mass_kg
            for r in curve_results
            if r.required_added_mass_kg is not None and r.required_added_mass_kg > 0
        )
        infeasible_targets = [
            float(t) for t, r in zip(targets, curve_results)
            if r.required_added_mass_kg is None
        ]
        if infeasible_targets:
            all_infeasible.append((table.name, infeasible_targets))

    lower = min(positive_masses) * 0.6 if positive_masses else 1.0
    upper = max(positive_masses) * 1.6 if positive_masses else 10.0
    if upper <= lower:
        upper = lower * 10.0
    axes.set_xscale("log")
    axes.set_yscale("log")
    axes.set_ylim(lower * 0.7, upper)

    for idx, (name, infeasible_targets) in enumerate(all_infeasible):
        y_marker = lower * (0.85 + 0.04 * (idx % 3))
        axes.scatter(
            infeasible_targets,
            [y_marker] * len(infeasible_targets),
            marker="x",
            s=36,
            label=f"{name}: infeasible",
        )

    if targets.min() <= nominal_target_sv <= targets.max():
        axes.axvline(
            nominal_target_sv,
            color="black",
            linestyle=":",
            linewidth=1.2,
            label=f"Nominal target ({nominal_target_sv:g} Sv)",
        )
    if targets.min() <= fallback_target_sv <= targets.max():
        axes.axvline(
            fallback_target_sv,
            color="gray",
            linestyle="-.",
            linewidth=1.2,
            label=f"Fallback target ({fallback_target_sv:g} Sv)",
        )

    quantity_label = response_tables[0].metadata.dose_quantity_label
    axes.set_xlabel(f"{lifetime_years:g}-year {quantity_label}")
    axes.set_ylabel("Added passive shield mass (kg)")
    axes.set_title(
        "Transport-backed added passive shield mass vs. dose target\n"
        f"Protected zone: {geometry.area_fraction * 100:g}% of full enclosure "
        f"({geometry.protected_area_m2:.2e} m²); active system mass excluded"
    )
    axes.grid(True, which="both", alpha=0.3)
    axes.legend(fontsize=8, loc="best")
    figure.tight_layout()
    return figure, axes, results
