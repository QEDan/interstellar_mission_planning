"""Normalized cosmic-ray spectrum and particle-transport response structures.

This module keeps public cosmic-ray spectrum import/validation separate from
particle-transport simulation and shielding mass calculations. It never
generates fabricated transport physics or falls back to illustrative curves.
"""

from dataclasses import dataclass, field
from hashlib import sha256
import json
from math import exp, isfinite, log, pi
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

SECONDS_PER_JULIAN_YEAR = 365.25 * 86400.0
EXPECTED_ENERGY_TYPE = "EKN"
EXPECTED_ENERGY_UNIT = "GeV/n"
EXPECTED_FLUX_UNIT = "1/(m^2*s*sr*GeV/n)"
EXPECTED_FLUENCE_UNIT = "1/(m^2*GeV/n)"

PathLike = Union[str, Path]


def sha256_file(path: PathLike) -> str:
    """Return the hex SHA-256 digest for a file."""
    digest = sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class SpectrumBin:
    """Single differential cosmic-ray flux measurement bin."""

    e_mean: float
    e_low: float
    e_high: float
    flux: float
    err_stat_minus: float = 0.0
    err_stat_plus: float = 0.0
    err_syst_minus: float = 0.0
    err_syst_plus: float = 0.0
    sub_exp: str = ""
    reference: str = ""
    phi_mv: Optional[float] = None
    distance_au: Optional[float] = None
    is_upper_limit: bool = False

    def __post_init__(self):
        for label, value in (
            ("e_mean", self.e_mean),
            ("e_low", self.e_low),
            ("e_high", self.e_high),
        ):
            if not isfinite(value) or value <= 0:
                raise ValueError(f"{label} must be finite and positive (got {value}).")
        if self.e_low > self.e_high:
            raise ValueError(
                f"Invalid energy bin ordering: e_low ({self.e_low}) > e_high ({self.e_high})."
            )
        tolerance = 1e-6 * max(self.e_high, 1.0)
        if not self.e_low - tolerance <= self.e_mean <= self.e_high + tolerance:
            raise ValueError(
                f"e_mean ({self.e_mean}) must lie within [{self.e_low}, {self.e_high}]."
            )
        for label, value in (
            ("flux", self.flux),
            ("err_stat_minus", self.err_stat_minus),
            ("err_stat_plus", self.err_stat_plus),
            ("err_syst_minus", self.err_syst_minus),
            ("err_syst_plus", self.err_syst_plus),
        ):
            if not isfinite(value) or value < 0:
                raise ValueError(f"{label} must be finite and nonnegative (got {value}).")

    @property
    def total_err_plus(self) -> float:
        """Quadrature sum of positive statistical and systematic errors."""
        return (self.err_stat_plus**2 + self.err_syst_plus**2) ** 0.5

    @property
    def total_err_minus(self) -> float:
        """Quadrature sum of negative statistical and systematic errors."""
        return (self.err_stat_minus**2 + self.err_syst_minus**2) ** 0.5


@dataclass(frozen=True)
class CosmicRaySpectrum:
    """Validated species-resolved cosmic-ray differential spectrum."""

    species: str
    bins: Tuple[SpectrumBin, ...]
    energy_type: str = EXPECTED_ENERGY_TYPE
    energy_unit: str = EXPECTED_ENERGY_UNIT
    flux_unit: str = EXPECTED_FLUX_UNIT
    source_name: str = ""
    retrieval_date: str = ""
    notes: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not self.species:
            raise ValueError("Spectrum species must not be empty.")
        if self.energy_type != EXPECTED_ENERGY_TYPE:
            raise ValueError(
                f"Unsupported energy_type {self.energy_type!r}; "
                f"expected {EXPECTED_ENERGY_TYPE!r}."
            )
        if self.energy_unit != EXPECTED_ENERGY_UNIT:
            raise ValueError(
                f"Unsupported energy_unit {self.energy_unit!r}; "
                f"expected {EXPECTED_ENERGY_UNIT!r}."
            )
        if self.flux_unit != EXPECTED_FLUX_UNIT:
            raise ValueError(
                f"Unsupported flux_unit {self.flux_unit!r}; "
                f"expected {EXPECTED_FLUX_UNIT!r}."
            )
        if not self.bins:
            raise ValueError(f"Spectrum for {self.species!r} must contain at least one bin.")
        sorted_bins = tuple(sorted(self.bins, key=lambda b: b.e_mean))
        object.__setattr__(self, "bins", sorted_bins)

    def active_bins(self) -> Tuple[SpectrumBin, ...]:
        """Return non-upper-limit bins with strictly positive flux."""
        return tuple(
            item for item in self.bins if not item.is_upper_limit and item.flux > 0
        )

    def energies_gev_per_n(self) -> np.ndarray:
        """Return sorted kinetic energies per nucleon for active bins."""
        return np.asarray([item.e_mean for item in self.active_bins()], dtype=float)

    def fluxes(self) -> np.ndarray:
        """Return differential directional fluxes for active bins."""
        return np.asarray([item.flux for item in self.active_bins()], dtype=float)

    def to_isotropic_fluence(self, exposure_years: float) -> "IsotropicFluenceSpectrum":
        """Convert directional differential flux to omnidirectional differential fluence.

        Under an isotropic field, F(E) = 4*pi * T * J(E), converting
        [1/(m^2*s*sr*GeV/n)] to [1/(m^2*GeV/n)].
        """
        if not isfinite(exposure_years) or exposure_years <= 0:
            raise ValueError("Exposure duration must be finite and positive.")
        bins = self.active_bins()
        if not bins:
            raise ValueError(f"No non-upper-limit positive flux bins for {self.species!r}.")
        factor = 4.0 * pi * exposure_years * SECONDS_PER_JULIAN_YEAR
        return IsotropicFluenceSpectrum(
            species=self.species,
            energies_gev_per_n=np.asarray([item.e_mean for item in bins], dtype=float),
            differential_fluence=np.asarray([item.flux * factor for item in bins], dtype=float),
            exposure_years=exposure_years,
            energy_unit=self.energy_unit,
            fluence_unit=EXPECTED_FLUENCE_UNIT,
            source_name=self.source_name,
        )

    def integrated_directional_flux(self) -> float:
        """Trapezoidally integrate directional flux over active bins [1/(m^2*s*sr)]."""
        energies = self.energies_gev_per_n()
        values = self.fluxes()
        if len(energies) < 2:
            raise ValueError("Need at least two active bins to integrate flux.")
        return float(np.trapezoid(values, energies) if hasattr(np, "trapezoid")
                     else np.trapz(values, energies))


@dataclass(frozen=True)
class IsotropicFluenceSpectrum:
    """Isotropic omnidirectional differential fluence spectrum."""

    species: str
    energies_gev_per_n: np.ndarray
    differential_fluence: np.ndarray
    exposure_years: float
    energy_unit: str = EXPECTED_ENERGY_UNIT
    fluence_unit: str = EXPECTED_FLUENCE_UNIT
    source_name: str = ""

    def __post_init__(self):
        if self.energy_unit != EXPECTED_ENERGY_UNIT:
            raise ValueError(f"Unsupported energy_unit {self.energy_unit!r}.")
        if self.fluence_unit != EXPECTED_FLUENCE_UNIT:
            raise ValueError(f"Unsupported fluence_unit {self.fluence_unit!r}.")
        if len(self.energies_gev_per_n) != len(self.differential_fluence):
            raise ValueError("Energy and fluence arrays must have equal length.")
        if len(self.energies_gev_per_n) == 0:
            raise ValueError("Fluence spectrum must not be empty.")
        if not np.all(np.isfinite(self.energies_gev_per_n)) or np.any(
            self.energies_gev_per_n <= 0
        ):
            raise ValueError("Energies must be finite and positive.")
        if not np.all(np.isfinite(self.differential_fluence)) or np.any(
            self.differential_fluence < 0
        ):
            raise ValueError("Fluences must be finite and nonnegative.")

    def integrated_fluence_per_m2(self) -> float:
        """Return total omnidirectional fluence [1/m^2] via trapezoidal integration."""
        if len(self.energies_gev_per_n) < 2:
            raise ValueError("Need at least two bins to integrate fluence.")
        integrator = getattr(np, "trapezoid", None) or np.trapz
        return float(integrator(self.differential_fluence, self.energies_gev_per_n))


def build_lis_envelope(
    species: str,
    low_energy_bins: Sequence[SpectrumBin],
    high_energy_bins: Sequence[SpectrumBin],
    *,
    high_energy_min_gev_per_n: float = 10.0,
    conservative_sigma: float = 1.0,
    source_name: str = "Voyager 1 LIS + high-energy CRDB",
    retrieval_date: str = "",
) -> Tuple[CosmicRaySpectrum, CosmicRaySpectrum]:
    """Construct nominal and conservative composite LIS spectra for one species.

    Low-energy bins (e.g., Voyager 1 outside the heliopause) are kept as-is.
    High-energy bins (e.g., AMS-02 where solar modulation is small) are retained
    above ``high_energy_min_gev_per_n``. Any gap between the two sets is bridged
    later on a log-log grid and documented in ``metadata``.
    """
    if not isfinite(high_energy_min_gev_per_n) or high_energy_min_gev_per_n <= 0:
        raise ValueError("high_energy_min_gev_per_n must be finite and positive.")
    if not isfinite(conservative_sigma) or conservative_sigma < 0:
        raise ValueError("conservative_sigma must be finite and nonnegative.")

    low_active = [b for b in low_energy_bins if not b.is_upper_limit and b.flux > 0]
    high_active = [
        b
        for b in high_energy_bins
        if not b.is_upper_limit and b.flux > 0 and b.e_mean >= high_energy_min_gev_per_n
    ]
    combined = sorted(low_active + high_active, key=lambda b: b.e_mean)
    if not combined:
        raise ValueError(f"No usable bins to build LIS envelope for {species!r}.")

    low_max = max(b.e_mean for b in low_active) if low_active else None
    high_min = min(b.e_mean for b in high_active) if high_active else None
    bridge_note = (
        f"Log-log gap between {low_max:.4g} and {high_min:.4g} GeV/n "
        "requires explicit parameterization/interpolation before transport."
        if low_max is not None and high_min is not None and high_min > low_max
        else "No unbridged energy gap between selected low- and high-energy bins."
    )
    meta = {
        "envelope": "nominal",
        "low_energy_count": len(low_active),
        "high_energy_count": len(high_active),
        "high_energy_min_gev_per_n": high_energy_min_gev_per_n,
        "conservative_sigma": conservative_sigma,
        "bridge_note": bridge_note,
    }
    nominal = CosmicRaySpectrum(
        species=species,
        bins=tuple(combined),
        source_name=source_name,
        retrieval_date=retrieval_date,
        notes=bridge_note,
        metadata=meta,
    )

    conservative_bins = tuple(
        SpectrumBin(
            e_mean=b.e_mean,
            e_low=b.e_low,
            e_high=b.e_high,
            flux=b.flux + conservative_sigma * b.total_err_plus,
            err_stat_minus=b.err_stat_minus,
            err_stat_plus=b.err_stat_plus,
            err_syst_minus=b.err_syst_minus,
            err_syst_plus=b.err_syst_plus,
            sub_exp=b.sub_exp,
            reference=b.reference,
            phi_mv=b.phi_mv,
            distance_au=b.distance_au,
            is_upper_limit=b.is_upper_limit,
        )
        for b in combined
    )
    cons_meta = dict(meta)
    cons_meta["envelope"] = f"conservative_+{conservative_sigma:g}sigma"
    conservative = CosmicRaySpectrum(
        species=species,
        bins=conservative_bins,
        source_name=source_name,
        retrieval_date=retrieval_date,
        notes=f"{bridge_note} Upper envelope uses +{conservative_sigma:g} sigma quadrature error.",
        metadata=cons_meta,
    )
    return nominal, conservative


def load_crdb_spectra_bundle(
    path: PathLike,
    *,
    metadata_path: Optional[PathLike] = None,
    verify_checksum: bool = True,
) -> Dict[str, Dict[str, CosmicRaySpectrum]]:
    """Load normalized CRDB spectra JSON written by ``fetch_cosmic_ray_spectra.py``.

    Returns ``{species: {'low_energy': ..., 'high_energy': ..., 'all': ...}}``
    and verifies the file checksum against metadata when requested.
    """
    data_path = Path(path)
    if not data_path.exists():
        raise FileNotFoundError(
            f"CRDB spectra file not found at {data_path}. "
            "Run `uv run python scripts/fetch_cosmic_ray_spectra.py` to download real data."
        )
    if verify_checksum:
        meta_file = Path(metadata_path) if metadata_path else data_path.parent / "metadata.json"
        if not meta_file.exists():
            raise FileNotFoundError(
                f"CRDB metadata file not found at {meta_file}; cannot verify checksum."
            )
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        expected = meta.get("checksums", {}).get(data_path.name)
        if not expected:
            raise ValueError(f"Metadata file {meta_file} has no checksum for {data_path.name!r}.")
        actual = sha256_file(data_path)
        if actual != expected:
            raise ValueError(
                f"Checksum mismatch for {data_path}: expected {expected}, got {actual}."
            )

    payload = json.loads(data_path.read_text(encoding="utf-8"))
    if payload.get("energy_type") != EXPECTED_ENERGY_TYPE:
        raise ValueError(f"Unexpected energy_type in {data_path}: {payload.get('energy_type')!r}.")
    retrieval_date = str(payload.get("retrieval_date", ""))
    result: Dict[str, Dict[str, CosmicRaySpectrum]] = {}
    for species, entry in payload.get("species", {}).items():
        all_bins = tuple(SpectrumBin(**item) for item in entry["bins"])
        low_bins = tuple(
            b for b in all_bins if b.sub_exp in entry.get("low_energy_sub_exps", [])
        )
        high_bins = tuple(
            b for b in all_bins if b.sub_exp in entry.get("high_energy_sub_exps", [])
        )
        result[species] = {
            "all": CosmicRaySpectrum(
                species=species,
                bins=all_bins,
                energy_type=payload["energy_type"],
                energy_unit=payload["energy_unit"],
                flux_unit=payload["flux_unit"],
                source_name="CRDB",
                retrieval_date=retrieval_date,
                metadata={
                    "low_energy_sub_exps": entry.get("low_energy_sub_exps", []),
                    "high_energy_sub_exps": entry.get("high_energy_sub_exps", []),
                },
            ),
        }
        if low_bins:
            result[species]["low_energy"] = CosmicRaySpectrum(
                species=species,
                bins=low_bins,
                energy_type=payload["energy_type"],
                energy_unit=payload["energy_unit"],
                flux_unit=payload["flux_unit"],
                source_name="CRDB (Voyager 1 LIS)",
                retrieval_date=retrieval_date,
            )
        if high_bins:
            result[species]["high_energy"] = CosmicRaySpectrum(
                species=species,
                bins=high_bins,
                energy_type=payload["energy_type"],
                energy_unit=payload["energy_unit"],
                flux_unit=payload["flux_unit"],
                source_name="CRDB (high-energy)",
                retrieval_date=retrieval_date,
            )
    if not result:
        raise ValueError(f"No species entries found in {data_path}.")
    return result


@dataclass(frozen=True)
class TransportMetadata:
    """Provenance record required for particle-transport dose-response tables."""

    source_tool: str
    tool_version: str
    physics_list: str
    production_cuts: str
    geometry: str
    random_seed: int
    species: Tuple[str, ...]
    spectrum_id: str
    spectrum_sha256: str
    material_stack: str
    scoring_quantity: str
    dose_quantity_label: str
    is_proxy: bool
    conversion_reference: str
    illustrative_only: bool = False
    spectrum_envelope: str = "nominal"
    scenario_label: str = ""
    notes: str = ""

    def __post_init__(self):
        required_text = (
            ("source_tool", self.source_tool),
            ("tool_version", self.tool_version),
            ("physics_list", self.physics_list),
            ("production_cuts", self.production_cuts),
            ("geometry", self.geometry),
            ("spectrum_id", self.spectrum_id),
            ("spectrum_sha256", self.spectrum_sha256),
            ("material_stack", self.material_stack),
            ("scoring_quantity", self.scoring_quantity),
            ("dose_quantity_label", self.dose_quantity_label),
            ("conversion_reference", self.conversion_reference),
        )
        for name, value in required_text:
            if not str(value).strip():
                raise ValueError(f"TransportMetadata.{name} must not be empty.")
        if not self.species:
            raise ValueError("TransportMetadata.species must list at least one species.")


@dataclass(frozen=True)
class ResponsePoint:
    """Single simulated dose-rate point at a discrete total areal density."""

    areal_density_g_per_cm2: float
    dose_rate_sv_per_year: float
    absorbed_dose_rate_gy_per_year: Optional[float] = None
    neutron_dose_rate_sv_per_year: Optional[float] = None
    fragment_dose_rate_sv_per_year: Optional[float] = None
    primary_dose_rate_sv_per_year: Optional[float] = None
    photon_dose_rate_sv_per_year: Optional[float] = None
    statistical_uncertainty_sv_per_year: Optional[float] = None

    def __post_init__(self):
        if not isfinite(self.areal_density_g_per_cm2) or self.areal_density_g_per_cm2 < 0:
            raise ValueError("areal_density_g_per_cm2 must be finite and nonnegative.")
        if not isfinite(self.dose_rate_sv_per_year) or self.dose_rate_sv_per_year < 0:
            raise ValueError("dose_rate_sv_per_year must be finite and nonnegative.")
        for label, value in (
            ("absorbed_dose_rate_gy_per_year", self.absorbed_dose_rate_gy_per_year),
            ("neutron_dose_rate_sv_per_year", self.neutron_dose_rate_sv_per_year),
            ("fragment_dose_rate_sv_per_year", self.fragment_dose_rate_sv_per_year),
            ("primary_dose_rate_sv_per_year", self.primary_dose_rate_sv_per_year),
            ("photon_dose_rate_sv_per_year", self.photon_dose_rate_sv_per_year),
            ("statistical_uncertainty_sv_per_year", self.statistical_uncertainty_sv_per_year),
        ):
            if value is not None and (not isfinite(value) or value < 0):
                raise ValueError(f"{label} must be finite and nonnegative when provided.")


@dataclass(frozen=True)
class DoseResponseTable:
    """Discrete particle-transport dose-response curve with strict interpolation.

    Preserves non-monotonic behavior (such as secondary-particle buildup peaks)
    and refuses to extrapolate outside the simulated areal-density range.
    """

    name: str
    added_material_density_kg_per_m3: float
    points: Tuple[ResponsePoint, ...]
    metadata: TransportMetadata
    interpolation: str = "log_linear"

    def __post_init__(self):
        if not self.name:
            raise ValueError("Response table name must not be empty.")
        if (
            not isfinite(self.added_material_density_kg_per_m3)
            or self.added_material_density_kg_per_m3 <= 0
        ):
            raise ValueError("added_material_density_kg_per_m3 must be finite and positive.")
        if len(self.points) < 2:
            raise ValueError("DoseResponseTable requires at least two simulated points.")
        if self.interpolation not in ("linear", "log_linear"):
            raise ValueError(
                f"Unsupported interpolation mode {self.interpolation!r}; "
                "use 'linear' or 'log_linear'."
            )
        ordered = tuple(sorted(self.points, key=lambda p: p.areal_density_g_per_cm2))
        xs = [p.areal_density_g_per_cm2 for p in ordered]
        if len(set(xs)) != len(xs):
            raise ValueError("Response table areal densities must be strictly unique.")
        object.__setattr__(self, "points", ordered)

    @property
    def areal_densities_g_per_cm2(self) -> np.ndarray:
        """Return sorted simulated areal densities in g/cm^2."""
        return np.asarray([p.areal_density_g_per_cm2 for p in self.points], dtype=float)

    @property
    def dose_rates_sv_per_year(self) -> np.ndarray:
        """Return simulated dose rates in Sv/year (or proxy unit labeled in metadata)."""
        return np.asarray([p.dose_rate_sv_per_year for p in self.points], dtype=float)

    @property
    def min_areal_density_g_per_cm2(self) -> float:
        """Lower bound of the simulated areal-density grid."""
        return self.points[0].areal_density_g_per_cm2

    @property
    def max_areal_density_g_per_cm2(self) -> float:
        """Upper bound of the simulated areal-density grid."""
        return self.points[-1].areal_density_g_per_cm2

    def is_monotone_nonincreasing(self) -> bool:
        """Return True if simulated dose rate never increases with areal density."""
        ys = self.dose_rates_sv_per_year
        return bool(np.all(np.diff(ys) <= 1e-15))

    def dose_rate_sv_per_year(self, areal_density_g_per_cm2: float) -> float:
        """Interpolate dose rate at ``areal_density_g_per_cm2`` within simulated bounds."""
        if not isfinite(areal_density_g_per_cm2):
            raise ValueError("areal_density_g_per_cm2 must be finite.")
        if (
            areal_density_g_per_cm2 < self.min_areal_density_g_per_cm2
            or areal_density_g_per_cm2 > self.max_areal_density_g_per_cm2
        ):
            raise ValueError(
                f"Areal density {areal_density_g_per_cm2:g} g/cm^2 is outside simulated "
                f"range [{self.min_areal_density_g_per_cm2:g}, "
                f"{self.max_areal_density_g_per_cm2:g}] g/cm^2; refusing to extrapolate."
            )
        xs = self.areal_densities_g_per_cm2
        ys = self.dose_rates_sv_per_year
        idx = int(np.searchsorted(xs, areal_density_g_per_cm2, side="right")) - 1
        idx = max(0, min(idx, len(xs) - 2))
        x0, x1 = float(xs[idx]), float(xs[idx + 1])
        y0, y1 = float(ys[idx]), float(ys[idx + 1])
        if areal_density_g_per_cm2 == x0:
            return y0
        if areal_density_g_per_cm2 == x1:
            return y1
        t = (areal_density_g_per_cm2 - x0) / (x1 - x0)
        if self.interpolation == "log_linear" and y0 > 0 and y1 > 0:
            return exp(log(y0) + t * (log(y1) - log(y0)))
        return y0 + t * (y1 - y0)

    def lifetime_dose_sv(
        self, areal_density_g_per_cm2: float, lifetime_years: float = 80.0
    ) -> float:
        """Return integrated lifetime dose at ``areal_density_g_per_cm2``."""
        if not isfinite(lifetime_years) or lifetime_years <= 0:
            raise ValueError("lifetime_years must be finite and positive.")
        return self.dose_rate_sv_per_year(areal_density_g_per_cm2) * lifetime_years


def load_response_tables(
    path: PathLike,
    *,
    require_non_illustrative: bool = True,
) -> List[DoseResponseTable]:
    """Load one or more validated transport :class:`DoseResponseTable` objects from JSON.

    Expects a JSON object with a ``tables`` list (or a single table object).
    Rejects illustrative tables when ``require_non_illustrative=True``.
    """
    table_path = Path(path)
    if not table_path.exists():
        raise FileNotFoundError(
            f"Transport response table not found at {table_path}. "
            "Run the Geant4 slab simulation in `radiation_transport/` "
            "(see `radiation_transport/README.md`) to generate validated data."
        )
    payload = json.loads(table_path.read_text(encoding="utf-8"))
    raw_tables = payload["tables"] if "tables" in payload else [payload]
    if not raw_tables:
        raise ValueError(f"No response tables found in {table_path}.")

    tables: List[DoseResponseTable] = []
    for raw in raw_tables:
        meta = TransportMetadata(
            source_tool=raw["metadata"]["source_tool"],
            tool_version=raw["metadata"]["tool_version"],
            physics_list=raw["metadata"]["physics_list"],
            production_cuts=raw["metadata"]["production_cuts"],
            geometry=raw["metadata"]["geometry"],
            random_seed=int(raw["metadata"]["random_seed"]),
            species=tuple(raw["metadata"]["species"]),
            spectrum_id=raw["metadata"]["spectrum_id"],
            spectrum_sha256=raw["metadata"]["spectrum_sha256"],
            material_stack=raw["metadata"]["material_stack"],
            scoring_quantity=raw["metadata"]["scoring_quantity"],
            dose_quantity_label=raw["metadata"]["dose_quantity_label"],
            is_proxy=bool(raw["metadata"]["is_proxy"]),
            conversion_reference=raw["metadata"]["conversion_reference"],
            illustrative_only=bool(raw["metadata"].get("illustrative_only", False)),
            spectrum_envelope=str(raw["metadata"].get("spectrum_envelope", "nominal")),
            scenario_label=str(raw["metadata"].get("scenario_label", "")),
            notes=str(raw["metadata"].get("notes", "")),
        )
        if require_non_illustrative and meta.illustrative_only:
            raise ValueError(
                f"Response table {raw.get('name', '<unnamed>')!r} is marked illustrative_only; "
                "refusing to mix illustrative curves into a transport-backed calculation."
            )
        points = tuple(ResponsePoint(**pt) for pt in raw["points"])
        tables.append(
            DoseResponseTable(
                name=raw["name"],
                added_material_density_kg_per_m3=float(raw["added_material_density_kg_per_m3"]),
                points=points,
                metadata=meta,
                interpolation=str(raw.get("interpolation", "log_linear")),
            )
        )
    return tables
