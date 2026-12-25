"""Plot transport-backed added passive shield mass vs. 80-year dose target.

Strictly plots validated particle-transport response tables (for example,
Geant4 outputs generated via ``radiation_transport/run_grid.py``). Refuses to
fall back to illustrative placeholder curves.
"""

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  # pylint: disable=wrong-import-position
import numpy as np  # noqa: E402  # pylint: disable=wrong-import-position

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.radiation import (  # noqa: E402  # pylint: disable=wrong-import-position
    CreditedMaterialInventory,
    DEFAULT_DISCOUNTED_REGOLITH_INVENTORY_KG,
    DEFAULT_FALLBACK_TARGET_DOSE_SV,
    DEFAULT_GROSS_REGOLITH_INVENTORY_KG,
    DEFAULT_NOMINAL_TARGET_DOSE_SV,
    DEFAULT_WATER_INVENTORY_KG,
    MaterialAllocation,
    ProtectedZoneGeometry,
    plot_response_shielding_mass_vs_dose,
    solve_nominal_and_fallback,
)
from src.radiation_data import (  # noqa: E402  # pylint: disable=wrong-import-position
    load_response_tables,
)

DEFAULT_RESPONSE_TABLE = REPO_ROOT / "data" / "radiation" / "geant4_response_table.json"
DEFAULT_OUTPUT = REPO_ROOT / "images" / "shielding_mass_vs_dose.png"


def parse_args() -> argparse.Namespace:
    """Parse CLI options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--response-table",
        type=Path,
        default=DEFAULT_RESPONSE_TABLE,
        help="Path to validated transport DoseResponseTable JSON.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Destination PNG path.",
    )
    parser.add_argument(
        "--area-fraction",
        type=float,
        default=0.10,
        help="Protected-zone fraction of full enclosure area (default 0.10; bracket 0.05/0.20).",
    )
    parser.add_argument(
        "--regolith-case",
        choices=("none", "discounted", "gross"),
        default="discounted",
        help="Existing regolith inventory credited into the protected-zone stack.",
    )
    parser.add_argument(
        "--credit-water",
        action="store_true",
        help="Also credit the Mission Specs water inventory (27,006,000 kg).",
    )
    parser.add_argument(
        "--lifetime-years",
        type=float,
        default=80.0,
        help="Resident exposure duration in years.",
    )
    parser.add_argument(
        "--min-log-dose",
        type=float,
        default=-0.5,
        help="Base-10 log of minimum target lifetime dose in Sv.",
    )
    parser.add_argument(
        "--max-log-dose",
        type=float,
        default=1.0,
        help="Base-10 log of maximum target lifetime dose in Sv.",
    )
    parser.add_argument(
        "--num-points",
        type=int,
        default=40,
        help="Number of log-spaced target dose samples.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=150,
        help="Output PNG resolution in DPI.",
    )
    return parser.parse_args()


def build_inventory(regolith_case: str, credit_water: bool) -> CreditedMaterialInventory:
    """Build non-overlapping credited existing material inventory."""
    allocations = []
    if credit_water:
        allocations.append(
            MaterialAllocation(
                name="water",
                available_mass_kg=DEFAULT_WATER_INVENTORY_KG,
                credited_mass_kg=DEFAULT_WATER_INVENTORY_KG,
                placement_note="Mission Specs water concentrated around protected zone.",
            )
        )
    if regolith_case == "discounted":
        allocations.append(
            MaterialAllocation(
                name="regolith",
                available_mass_kg=DEFAULT_DISCOUNTED_REGOLITH_INVENTORY_KG,
                credited_mass_kg=DEFAULT_DISCOUNTED_REGOLITH_INVENTORY_KG,
                placement_note="Wiki discounted regolith (90% reduction case).",
            )
        )
    elif regolith_case == "gross":
        allocations.append(
            MaterialAllocation(
                name="regolith",
                available_mass_kg=DEFAULT_GROSS_REGOLITH_INVENTORY_KG,
                credited_mass_kg=DEFAULT_GROSS_REGOLITH_INVENTORY_KG,
                placement_note="Wiki gross regolith inventory.",
            )
        )
    return CreditedMaterialInventory(tuple(allocations))


def main() -> None:
    """Load validated transport responses, solve targets, save PNG, and summarize."""
    args = parse_args()
    tables = load_response_tables(args.response_table, require_non_illustrative=True)
    geometry = ProtectedZoneGeometry(area_fraction=args.area_fraction)
    inventory = build_inventory(args.regolith_case, args.credit_water)
    targets = np.logspace(args.min_log_dose, args.max_log_dose, args.num_points)

    figure, _, _ = plot_response_shielding_mass_vs_dose(
        targets,
        tables,
        geometry,
        inventories=[inventory],
        lifetime_years=args.lifetime_years,
        nominal_target_sv=DEFAULT_NOMINAL_TARGET_DOSE_SV,
        fallback_target_sv=DEFAULT_FALLBACK_TARGET_DOSE_SV,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=args.dpi, bbox_inches="tight")
    plt.close(figure)

    print(f"Saved transport-backed plot to {args.output}")
    print(
        f"Protected zone: {geometry.area_fraction * 100:g}% "
        f"({geometry.protected_area_m2:.3e} m^2); "
        f"credited baseline: {inventory.total_credited_mass_kg:.3e} kg "
        f"({inventory.baseline_areal_density_g_per_cm2(geometry):.2f} g/cm^2)"
    )
    for table in tables:
        pair = solve_nominal_and_fallback(
            table, geometry, inventory, lifetime_years=args.lifetime_years
        )
        print(f"Table: {table.name} ({table.metadata.spectrum_envelope})")
        for key in ("nominal", "fallback"):
            res = pair[key]
            if res.required_added_mass_kg is None:
                print(f"  {key} ({res.target_dose_sv:g} Sv): infeasible ({res.notes})")
            else:
                print(
                    f"  {key} ({res.target_dose_sv:g} Sv): "
                    f"~{res.rounded_added_mass_kg:.1g} kg rounded "
                    f"(raw {res.required_added_mass_kg:.3e} kg, "
                    f"{res.required_added_areal_density_g_per_cm2:.2f} g/cm^2 added)"
                )


if __name__ == "__main__":
    main()
