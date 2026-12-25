"""Run the compiled Geant4 ``shield_slab`` app over a discrete areal-density grid.

This runner fails clearly if Geant4 / ``shield_slab`` is not installed; it
never generates synthetic or placeholder transport results.
"""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.radiation_data import (  # noqa: E402  # pylint: disable=wrong-import-position
    SECONDS_PER_JULIAN_YEAR,
    build_lis_envelope,
    load_crdb_spectra_bundle,
    sha256_file,
)

DEFAULT_GRID_G_PER_CM2 = (0.0, 1.0, 3.0, 10.0, 30.0, 100.0)
DEFAULT_SPECIES = ("H", "He", "C", "O", "Fe")
DEFAULT_SPECTRA_PATH = REPO_ROOT / "data" / "radiation" / "crdb_spectra.json"
DEFAULT_OUTPUT_PATH = REPO_ROOT / "data" / "radiation" / "geant4_response_table.json"


def parse_args() -> argparse.Namespace:
    """Parse CLI options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--binary",
        type=Path,
        default=REPO_ROOT / "radiation_transport" / "build" / "shield_slab",
        help="Path to compiled Geant4 shield_slab executable.",
    )
    parser.add_argument(
        "--spectra",
        type=Path,
        default=DEFAULT_SPECTRA_PATH,
        help="Path to normalized CRDB spectra JSON.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Output DoseResponseTable JSON path.",
    )
    parser.add_argument(
        "--added-material",
        default="G4_POLYETHYLENE",
        help="Geant4 NIST material name for added passive layer.",
    )
    parser.add_argument(
        "--added-density-kg-m3",
        type=float,
        default=940.0,
        help="Bulk density of the added passive material in kg/m^3.",
    )
    parser.add_argument(
        "--baseline-material",
        default="LUNAR_REGOLITH_PROXY",
        help="Baseline credited material name (or 'none').",
    )
    parser.add_argument(
        "--baseline-g-per-cm2",
        type=float,
        default=0.0,
        help="Baseline credited material areal density in g/cm^2.",
    )
    parser.add_argument(
        "--physics-list",
        default="QGSP_BIC_HP",
        help="Geant4 reference physics list.",
    )
    parser.add_argument(
        "--events",
        type=int,
        default=5000,
        help="Primaries simulated per (species, energy, areal_density) job.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base random seed.",
    )
    parser.add_argument(
        "--grid",
        type=float,
        nargs="+",
        default=list(DEFAULT_GRID_G_PER_CM2),
        help="Discrete added areal densities in g/cm^2.",
    )
    parser.add_argument(
        "--envelope",
        choices=("nominal", "conservative"),
        default="nominal",
        help="CRDB/Voyager spectrum envelope to transport.",
    )
    parser.add_argument(
        "--radiation-quality-proxy",
        type=float,
        default=3.8,
        help=(
            "Explicitly documented dose-equivalent proxy quality factor Q used "
            "to convert Gy -> Sv_eq when species-resolved organ weighting is absent."
        ),
    )
    return parser.parse_args()


def _resolve_binary(path: Path) -> Path:
    if path.exists():
        return path
    found = shutil.which("shield_slab")
    if found:
        return Path(found)
    raise FileNotFoundError(
        f"Compiled Geant4 executable not found at {path}. "
        "Install Geant4 and build `radiation_transport/` first "
        "(see `radiation_transport/README.md`). No fallback data generated."
    )


def main() -> None:
    """Execute the discrete Geant4 transport grid and write a DoseResponseTable JSON."""
    args = parse_args()
    binary = _resolve_binary(args.binary)
    bundle = load_crdb_spectra_bundle(args.spectra, verify_checksum=True)
    spectrum_sha = sha256_file(args.spectra)

    # Coarse log-spaced representative energies per species [GeV/n].
    energy_bins_gev_n = np.geomspace(0.05, 100.0, 8)
    points: List[dict] = []
    geant4_version = ""

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for added_x in sorted(args.grid):
            total_gy_per_yr = 0.0
            total_neutron_frac = 0.0
            total_fragment_frac = 0.0
            total_primary_frac = 0.0
            total_photon_frac = 0.0
            weight_sum = 0.0

            for species in DEFAULT_SPECIES:
                if species not in bundle:
                    continue
                low = bundle[species]["low_energy"].active_bins()
                high = bundle[species]["high_energy"].active_bins()
                nom, cons = build_lis_envelope(species, low, high)
                spectrum = nom if args.envelope == "nominal" else cons
                e_data = spectrum.energies_gev_per_n()
                j_data = spectrum.fluxes()
                # Log-log interpolation across the documented Voyager-AMS gap.
                j_interp = np.exp(
                    np.interp(np.log(energy_bins_gev_n), np.log(e_data), np.log(j_data))
                )
                widths = np.gradient(energy_bins_gev_n)
                for idx, (energy, flux, de) in enumerate(zip(energy_bins_gev_n, j_interp, widths)):
                    out_json = tmp / f"{species}_{added_x}_{idx}.json"
                    cmd = [
                        str(binary),
                        "--species", species,
                        "--energy-gev-per-n", f"{energy:.6g}",
                        "--baseline-material", args.baseline_material,
                        "--baseline-g-per-cm2", f"{args.baseline_g_per_cm2:.6g}",
                        "--added-material", args.added_material,
                        "--added-g-per-cm2", f"{added_x:.6g}",
                        "--physics-list", args.physics_list,
                        "--events", str(args.events),
                        "--seed", str(args.seed + idx),
                        "--output", str(out_json),
                    ]
                    subprocess.run(cmd, check=True)
                    rec: Dict[str, float] = json.loads(out_json.read_text(encoding="utf-8"))
                    geant4_version = str(rec["geant4_version"])
                    fluence_per_yr = 4.0 * np.pi * SECONDS_PER_JULIAN_YEAR * flux * de
                    gy_yr = rec["absorbed_dose_gy_per_primary_per_m2"] * fluence_per_yr
                    total_gy_per_yr += gy_yr
                    total_neutron_frac += gy_yr * rec["neutron_edep_fraction"]
                    total_fragment_frac += gy_yr * rec["fragment_edep_fraction"]
                    total_primary_frac += gy_yr * rec["primary_edep_fraction"]
                    total_photon_frac += gy_yr * rec["photon_edep_fraction"]
                    weight_sum += gy_yr

            q_proxy = args.radiation_quality_proxy
            total_sv_eq_yr = total_gy_per_yr * q_proxy
            points.append(
                {
                    "areal_density_g_per_cm2": args.baseline_g_per_cm2 + added_x,
                    "dose_rate_sv_per_year": total_sv_eq_yr,
                    "absorbed_dose_rate_gy_per_year": total_gy_per_yr,
                    "primary_dose_rate_sv_per_year": (
                        (total_primary_frac / weight_sum) * total_sv_eq_yr if weight_sum else 0.0
                    ),
                    "neutron_dose_rate_sv_per_year": (
                        (total_neutron_frac / weight_sum) * total_sv_eq_yr if weight_sum else 0.0
                    ),
                    "fragment_dose_rate_sv_per_year": (
                        (total_fragment_frac / weight_sum) * total_sv_eq_yr if weight_sum else 0.0
                    ),
                    "photon_dose_rate_sv_per_year": (
                        (total_photon_frac / weight_sum) * total_sv_eq_yr if weight_sum else 0.0
                    ),
                }
            )

    payload = {
        "tables": [
            {
                "name": f"Geant4 {args.added_material}",
                "added_material_density_kg_per_m3": args.added_density_kg_m3,
                "interpolation": "log_linear",
                "metadata": {
                    "source_tool": "Geant4",
                    "tool_version": geant4_version,
                    "physics_list": args.physics_list,
                    "production_cuts": "1 mm default",
                    "geometry": "layered slab + 30 cm G4_WATER phantom",
                    "random_seed": args.seed,
                    "species": list(DEFAULT_SPECIES),
                    "spectrum_id": args.spectra.name,
                    "spectrum_sha256": spectrum_sha,
                    "material_stack": f"{args.baseline_material} + {args.added_material}",
                    "scoring_quantity": "energy_deposition_with_species_breakdown",
                    "dose_quantity_label": "dose equivalent proxy (Sv)",
                    "is_proxy": True,
                    "conversion_reference": (
                        f"Constant Q={args.radiation_quality_proxy:g} proxy "
                        "(replace with ICRP fluence-to-dose or LET-based Q for final study)"
                    ),
                    "illustrative_only": False,
                    "spectrum_envelope": args.envelope,
                },
                "points": points,
            }
        ]
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote transport-backed response table to {args.output}")


if __name__ == "__main__":
    main()
