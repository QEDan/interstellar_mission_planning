# Geant4 Slab/Phantom Radiation Transport

This directory contains reproducible **Geant4** slab/phantom models for
computing dose-response tables (`data/radiation/geant4_response_table.json`)
from public CRDB/Voyager 1 cosmic-ray spectra
(`data/radiation/crdb_spectra.json`).

Two frontends are provided:

* **`shield_slab_pybind.py`** *(used to generate the checked-in response
  tables)* — runs directly in Python using `geant4-pybind` (`geant4-11-05`)
  installed via `uv` in a dedicated virtual environment.
* **`shield_slab.cc` + `run_grid.py`** — standalone C++ Geant4 app for systems
  with a native C++ Geant4 SDK and CMake.

## Data Files & What Is Tracked

* **Ignored in git (`data/radiation/raw/`):** full unmodified CRDB CSV dumps
  (`~1.3 MB`). Regenerate anytime with:

  ```bash
  uv run python scripts/fetch_cosmic_ray_spectra.py
  ```

* **Tracked in git:**
  * `data/radiation/crdb_spectra.json` — filtered Voyager 1 LIS + AMS-02 bins
    used for transport (matches `spectrum_sha256` in the response table).
  * `data/radiation/metadata.json` — query URLs, retrieval date, citations,
    limitations, and SHA-256 checksums.
  * `data/radiation/geant4_response_table.json` — Geant4 `QGSP_BIC_HP` dose
    response tables (`~4.5 h` compute on 4 cores).
  * `data/radiation/msl_rad_check.json` — MSL RAD cruise validation check
    against Zeitlin et al. (2013).
* **Local build dir (`radiation_transport/build/`):** ignored in git.
* **Geant4 physics datasets (`~2.2 GB`):** downloaded outside the repo to
  `~/.geant4_pybind/` on first import of `geant4_pybind`.

## Option A: `geant4-pybind` (Recommended, via `uv`)

```bash
mkdir -p ~/software/geant4
uv venv ~/software/geant4 --python 3.9
uv pip install --python ~/software/geant4/bin/python geant4-pybind numpy
```

On first import, `geant4_pybind` prompts to download official CERN datasets
(`G4NDL4.7.1`, `G4EMLOW9.0`, etc.) into `~/.geant4_pybind/`.

### Validate & Run

```bash
# 1. Fetch public CRDB spectra (if re-downloading raw CSVs or refreshing)
uv run python scripts/fetch_cosmic_ray_spectra.py

# 2. Stopping-power sanity check (1 GeV proton in 2 cm G4_WATER)
~/software/geant4/bin/python radiation_transport/shield_slab_pybind.py --mode selftest

# 3. Order-of-magnitude check vs. MSL RAD cruise (Zeitlin et al. 2013)
~/software/geant4/bin/python radiation_transport/shield_slab_pybind.py \
  --mode msl-check --events 400 --cut-mm 2.0

# 4. Full transport grid (~4.5 h on 4 cores at 0-600 g/cm^2)
~/software/geant4/bin/python radiation_transport/shield_slab_pybind.py \
  --mode grid \
  --materials G4_POLYETHYLENE:940 LUNAR_REGOLITH_PROXY:1800 \
  --envelopes nominal conservative \
  --grid 0 1 3 10 30 100 300 600 \
  --n-energies 7 \
  --events 300 \
  --cut-mm 2.0 \
  --workers 4 \
  --output data/radiation/geant4_response_table.json

# 5. Generate transport-backed shielding mass vs. dose plot
uv run python scripts/plot_radiation_shielding.py \
  --response-table data/radiation/geant4_response_table.json \
  --area-fraction 0.10 \
  --regolith-case discounted \
  --credit-water \
  --min-log-dose 0.0 \
  --max-log-dose 2.0 \
  --num-points 60 \
  --output images/shielding_mass_vs_dose.png
```

## Option B: Native C++ Geant4 SDK

Prerequisites: Geant4 (>= 11.x with `G4NDL` / `QGSP_BIC_HP` datasets), CMake
(>= 3.16), and a C++17 compiler.

```bash
cmake -S radiation_transport -B radiation_transport/build
cmake --build radiation_transport/build -j
uv run python radiation_transport/run_grid.py \
  --physics-list QGSP_BIC_HP \
  --added-material G4_POLYETHYLENE \
  --baseline-material LUNAR_REGOLITH_PROXY \
  --baseline-g-per-cm2 0 \
  --events 5000 \
  --envelope nominal \
  --output data/radiation/geant4_response_table.json
```

## Physics & Limitations

* Uses `QGSP_BIC_HP` (GeV/nucleon cosmic rays + high-precision neutron transport
  via `G4NDL4.7.1`).
* `shield_slab_pybind.py` attaches a `G4VSensitiveDetector` solely to the
  `2 cm` `G4_WATER` scoring slab (normal incidence representing a compact
  spherical shell around the protected zone) and computes step-level **ICRP 60
  $Q(L_\infty)$** using `G4EmCalculator.ComputeElectronicDEDX` in water — **not**
  organ-weighted ICRP 103 effective dose.
* `run_grid.py` (C++ path) scores absorbed dose in a `30 cm` `G4_WATER` slab
  and applies an explicit constant quality-factor proxy (`Q = 3.8`).
* Both paths report primary, neutron, charged-fragment, and photon/electron
  breakdowns and are intended for plausible scenario estimates, not safety
  certification.

## References

* Allison et al. (2016), *Nucl. Instrum. Methods Phys. Res. A* 835, 186–225
  (Geant4).
* Cummings et al. (2016), *ApJ* 831, 18 (Voyager 1 LIS).
* Zeitlin et al. (2013), *Science* 340, 1080–1084 (MSL RAD cruise cross-check).
* Maurin et al. (2014, 2020, 2023), CRDB (`https://lpsc.in2p3.fr/crdb/`).
