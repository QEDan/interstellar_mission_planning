"""Fetch public cosmic-ray spectra from CRDB and save raw/normalized datasets.

Queries the official LPSC Cosmic-Ray Data Base (CRDB) REST interface
(https://lpsc.in2p3.fr/crdb/rest.php) for H, He, C, O, and Fe fluxes as a
function of kinetic energy per nucleon (EKN, in GeV/n). Fails loudly if the
endpoint, schema, or expected reference sub-experiments are unavailable; never
substitutes fabricated data.
"""

import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Dict, List, Optional, Tuple

import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.radiation_data import (  # noqa: E402  # pylint: disable=wrong-import-position
    EXPECTED_ENERGY_TYPE,
    EXPECTED_ENERGY_UNIT,
    EXPECTED_FLUX_UNIT,
    SpectrumBin,
    sha256_file,
)

CRDB_REST_URL = "https://lpsc.in2p3.fr/crdb/rest.php"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "radiation"
DEFAULT_SPECIES = ("H", "He", "C", "O", "Fe")

# Selected published Voyager 1 LIS (Cummings et al. 2016) and AMS-02
# high-energy datasets verified to exist in CRDB.
SELECTED_SUB_EXPS: Dict[str, Dict[str, Tuple[str, ...]]] = {
    "H": {
        "low_energy": (
            "Voyager1-LET (2012/12-2015/06)",
            "Voyager1-HET-Aend (2012/12-2015/06)",
            "Voyager1-HET (2012/12-2015/06)",
        ),
        "high_energy": ("AMS02 (2011/05-2018/05)",),
    },
    "He": {
        "low_energy": (
            "Voyager1-LET (2012/12-2015/06)",
            "Voyager1-HET-Aend (2012/12-2015/06)",
            "Voyager1-HET (2012/12-2015/06)",
        ),
        "high_energy": ("AMS02 (2011/05-2018/05)",),
    },
    "C": {
        "low_energy": (
            "Voyager1-LET (2012/12-2015/06)",
            "Voyager1-HET-Aend (2012/12-2015/06)",
            "Voyager1-HET-Bend (2012/12-2014/12)",
        ),
        "high_energy": ("AMS02 (2011/05-2018/05)",),
    },
    "O": {
        "low_energy": (
            "Voyager1-LET (2012/12-2015/06)",
            "Voyager1-HET-Aend (2012/12-2015/06)",
            "Voyager1-HET-Bend (2012/12-2014/12)",
        ),
        "high_energy": ("AMS02 (2011/05-2018/05)",),
    },
    "Fe": {
        "low_energy": (
            "Voyager1-LET (2012/12-2015/06)",
            "Voyager1-HET-Aend (2012/12-2015/06)",
            "Voyager1-HET-Bend (2012/12-2014/12)",
        ),
        "high_energy": ("AMS02 (2011/05-2019/10)",),
    },
}


def parse_args() -> argparse.Namespace:
    """Parse CLI options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory to store raw CSV, normalized JSON, and metadata.",
    )
    parser.add_argument(
        "--species",
        nargs="+",
        default=list(DEFAULT_SPECIES),
        choices=list(DEFAULT_SPECIES),
        help="Species to retrieve from CRDB.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="HTTP request timeout in seconds.",
    )
    return parser.parse_args()


def _parse_optional_float(value: str) -> Optional[float]:
    text = value.strip()
    if not text:
        return None
    return float(text)


def parse_crdb_csv(
    csv_text: str,
    species: str,
    allowed_sub_exps: Optional[set] = None,
) -> Tuple[List[str], List[SpectrumBin], int]:
    """Parse CRDB CSV text into citation headers, validated SpectrumBin rows, and row count."""
    header_lines: List[str] = []
    data_lines: List[str] = []
    for line in csv_text.splitlines():
        if not line.strip():
            continue
        if line.startswith("#"):
            header_lines.append(line)
        else:
            data_lines.append(line)
    if not header_lines or not data_lines:
        raise RuntimeError(
            f"Unexpected empty or headerless CRDB response for species {species!r}."
        )
    if not any("CRDB" in line for line in header_lines):
        raise RuntimeError(
            f"Response header for {species!r} does not look like a CRDB export."
        )

    bins: List[SpectrumBin] = []
    total_rows = 0
    for row in csv.reader(data_lines):
        total_rows += 1
        if len(row) < 16:
            raise RuntimeError(
                f"Expected >=16 CSV columns from CRDB for {species!r}, got {len(row)}."
            )
        if row[2].strip() != EXPECTED_ENERGY_TYPE:
            raise RuntimeError(
                f"Unexpected CRDB energy axis {row[2]!r} for {species!r}; "
                f"expected {EXPECTED_ENERGY_TYPE!r}."
            )
        sub_exp = row[1].strip()
        if allowed_sub_exps is not None and sub_exp not in allowed_sub_exps:
            continue
        bins.append(
            SpectrumBin(
                e_mean=float(row[3]),
                e_low=float(row[4]),
                e_high=float(row[5]),
                flux=float(row[6]),
                err_stat_minus=float(row[7] or 0.0),
                err_stat_plus=float(row[8] or 0.0),
                err_syst_minus=float(row[9] or 0.0),
                err_syst_plus=float(row[10] or 0.0),
                sub_exp=sub_exp,
                reference=row[11].strip(),
                phi_mv=_parse_optional_float(row[12]),
                distance_au=_parse_optional_float(row[13]),
                is_upper_limit=(row[15].strip() == "1"),
            )
        )
    return header_lines, bins, total_rows


def fetch_species(species: str, timeout: float) -> Tuple[str, Dict[str, str]]:
    """Fetch raw CRDB CSV for one species."""
    params = {
        "num": species,
        "energy_type": EXPECTED_ENERGY_TYPE,
        "energy_convert_level": "2",
        "format": "csv",
    }
    response = requests.get(CRDB_REST_URL, params=params, timeout=timeout)
    response.raise_for_status()
    return response.text, params


def main() -> None:
    """Download, validate, normalize, and record checksums for CRDB spectra."""
    args = parse_args()
    raw_dir = args.output_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    retrieval_date = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    normalized_species: Dict[str, dict] = {}
    checksums: Dict[str, str] = {}
    citations: List[str] = []
    queries: Dict[str, dict] = {}

    for species in args.species:
        print(f"Fetching CRDB data for {species}...")
        raw_text, params = fetch_species(species, timeout=args.timeout)
        queries[species] = {"url": CRDB_REST_URL, "params": params}
        raw_path = raw_dir / f"{species}.csv"
        raw_path.write_text(raw_text, encoding="utf-8")
        checksums[f"raw/{raw_path.name}"] = sha256_file(raw_path)

        selection = SELECTED_SUB_EXPS[species]
        wanted_low = set(selection["low_energy"])
        wanted_high = set(selection["high_energy"])
        headers, selected_bins, total_rows = parse_crdb_csv(
            raw_text, species, allowed_sub_exps=(wanted_low | wanted_high)
        )
        if not citations:
            citations = [
                line.lstrip("# ").strip()
                for line in headers
                if line.startswith("#  -")
            ]

        found_exps = {item.sub_exp for item in selected_bins}
        missing = sorted((wanted_low | wanted_high) - found_exps)
        if missing:
            raise RuntimeError(
                f"Expected CRDB sub-experiments missing for {species!r}: {missing}. "
                "Refusing to substitute alternate or fabricated datasets."
            )

        selected_bins.sort(key=lambda b: (b.e_mean, b.sub_exp))
        normalized_species[species] = {
            "low_energy_sub_exps": list(selection["low_energy"]),
            "high_energy_sub_exps": list(selection["high_energy"]),
            "references": sorted({item.reference for item in selected_bins if item.reference}),
            "bin_count": len(selected_bins),
            "bins": [asdict(item) for item in selected_bins],
        }
        print(
            f"  kept {len(selected_bins)} bins from "
            f"{len(found_exps)} sub-experiments (out of {total_rows} total rows)"
        )

    bundle_path = args.output_dir / "crdb_spectra.json"
    bundle = {
        "source": "CRDB (https://lpsc.in2p3.fr/crdb/)",
        "retrieval_date": retrieval_date,
        "energy_type": EXPECTED_ENERGY_TYPE,
        "energy_unit": EXPECTED_ENERGY_UNIT,
        "flux_unit": EXPECTED_FLUX_UNIT,
        "notes": (
            "Low-energy bins are Voyager 1 measurements outside the heliopause "
            "(Cummings et al. 2016, ApJ 831, 18). High-energy bins are AMS-02 "
            "measurements collected at 1 AU; use them only where solar modulation "
            "is small (e.g., >=10 GeV/n) and document any bridged gap."
        ),
        "species": normalized_species,
    }
    bundle_path.write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
    checksums[bundle_path.name] = sha256_file(bundle_path)

    metadata_path = args.output_dir / "metadata.json"
    metadata = {
        "retrieval_date_utc": retrieval_date,
        "endpoint": CRDB_REST_URL,
        "energy_type": EXPECTED_ENERGY_TYPE,
        "energy_unit": EXPECTED_ENERGY_UNIT,
        "flux_unit": EXPECTED_FLUX_UNIT,
        "crdb_citations": citations,
        "queries": queries,
        "selected_sub_experiments": {
            species: SELECTED_SUB_EXPS[species] for species in args.species
        },
        "limitations": [
            "AMS-02 data were measured at 1 AU with residual solar modulation (phi ~590-640 MV).",
            "Energy gap exists between Voyager 1 HET upper energies and high-energy AMS-02 bins.",
            "CRDB provides flux measurements only, not dose conversion or particle transport.",
        ],
        "checksums": checksums,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Saved normalized bundle to {bundle_path}")
    print(f"Saved provenance metadata to {metadata_path}")


if __name__ == "__main__":
    main()
