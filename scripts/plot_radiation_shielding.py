"""Generate the radiation shielding mass vs. target lifetime dose screening plot."""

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
    ExposureSegment,
    RadiationAssumptions,
    illustrative_material_models,
    required_shielding_mass_vs_target_dose,
)


DEFAULT_OUTPUT = REPO_ROOT / "images" / "shielding_mass_vs_dose.png"


def parse_args() -> argparse.Namespace:
    """Parse command-line options for the screening plot."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Destination PNG path.",
    )
    parser.add_argument(
        "--dose-rate",
        type=float,
        default=0.5,
        help="Constant unshielded effective dose rate in Sv/year.",
    )
    parser.add_argument(
        "--lifetime-years",
        type=float,
        default=80.0,
        help="Resident lifetime in years.",
    )
    parser.add_argument(
        "--log-sigma",
        type=float,
        default=0.35,
        help="Shared lognormal dose-rate uncertainty (log sigma).",
    )
    parser.add_argument(
        "--percentile",
        type=float,
        default=0.95,
        help="Protection percentile for unshielded lifetime dose.",
    )
    parser.add_argument(
        "--cylinder-count",
        type=int,
        default=2,
        help="Number of habitat cylinders.",
    )
    parser.add_argument(
        "--cylinder-radius-m",
        type=float,
        default=3200.0,
        help="Habitat cylinder radius in meters.",
    )
    parser.add_argument(
        "--cylinder-length-m",
        type=float,
        default=16000.0,
        help="Habitat cylinder length in meters.",
    )
    parser.add_argument(
        "--min-log-dose",
        type=float,
        default=-2.0,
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
        default=100,
        help="Number of log-spaced target dose samples.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=150,
        help="Output PNG resolution in DPI.",
    )
    return parser.parse_args()


def main() -> None:
    """Build assumptions, generate the plot, save the PNG, and print a summary."""
    args = parse_args()
    assumptions = RadiationAssumptions(
        exposure_profile=[ExposureSegment(args.lifetime_years, args.dose_rate)],
        log_dose_rate_sigma=args.log_sigma,
        lifetime_years=args.lifetime_years,
        protection_percentile=args.percentile,
        cylinder_count=args.cylinder_count,
        cylinder_radius_m=args.cylinder_radius_m,
        cylinder_length_m=args.cylinder_length_m,
    )
    target_doses_sv = np.logspace(args.min_log_dose, args.max_log_dose, args.num_points)
    materials = illustrative_material_models()

    figure, axes, results = required_shielding_mass_vs_target_dose(
        target_doses_sv,
        assumptions,
        materials=materials,
    )
    figure.set_size_inches(10, 6.5)
    axes.set_title(
        "Illustrative shielding screening; not particle-transport validated\n"
        f"{args.lifetime_years:g} yr @ {args.dose_rate:g} Sv/yr "
        f"(log σ={args.log_sigma:g}, p{args.percentile * 100:g} = "
        f"{assumptions.unshielded_lifetime_dose_sv:.2f} Sv unshielded; "
        f"{args.cylinder_count}× r={args.cylinder_radius_m:g} m, "
        f"L={args.cylinder_length_m:g} m)"
    )
    axes.legend(fontsize=8, loc="best")
    figure.tight_layout()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=args.dpi, bbox_inches="tight")
    plt.close(figure)

    print(f"Saved plot to {args.output}")
    print(f"Full enclosure area: {assumptions.full_enclosure_area_m2:.3e} m^2")
    print(
        f"Unshielded lifetime dose (p{args.percentile * 100:g}): "
        f"{assumptions.unshielded_lifetime_dose_sv:.3f} Sv"
    )
    for name, material_results in results.items():
        feasible = [r for r in material_results if r.required_mass_kg is not None]
        if feasible:
            lowest = min(feasible, key=lambda r: r.target_dose_sv)
            highest = max(feasible, key=lambda r: r.target_dose_sv)
            print(
                f"  {name}: {len(feasible)}/{len(material_results)} feasible; "
                f"lowest feasible target={lowest.target_dose_sv:.3f} Sv "
                f"({lowest.required_mass_kg:.3e} kg, {lowest.required_thickness_m:.2f} m); "
                f"at {highest.target_dose_sv:.3f} Sv: "
                f"{highest.required_mass_kg:.3e} kg ({highest.required_thickness_m:.2f} m)"
            )
        else:
            print(f"  {name}: 0/{len(material_results)} feasible")


if __name__ == "__main__":
    main()
