# interstellar_mission_planning
Some tools for planning interstellar missions

# Example mission

The following shows an example mission from the solar system to Proxima Centauri (4.244 light-years). We begin with a 1kg payload and 1000kg of fuel. We assume the exhaust velocity is 500km/s, which is consistent with a fusion rocket. Burning 900kg of fuel accelerates us to a cruising speed of just under 0.4 percent the speed of light (i.e. 0.004c). The trip takes more than 1100 years.

![Plots for example mission](images/proxima_centauri.png)

Currently, we assume that fuel escaping the suns gravity is negligible and that the mission is non-relativistic.

## Radiation shielding screening

`src.radiation` provides an assumption-driven screening API for plotting added
full-enclosure shield mass against a resident lifetime effective-dose target.
Its bundled water, polyethylene, aluminum, and regolith response curves are
illustrative placeholders only; they are not based on validated particle
transport and must not be used to claim a medically safe design. Supply the
unshielded dose-rate profile and its shared lognormal uncertainty explicitly.
The model uses a simple primary attenuation plus secondary-particle buildup
curve and reports targets below the modeled minimum response as infeasible.

```python
import matplotlib.pyplot as plt
import numpy as np

from src.radiation import (
    ExposureSegment,
    RadiationAssumptions,
    required_shielding_mass_vs_target_dose,
)

assumptions = RadiationAssumptions(
    exposure_profile=[
        ExposureSegment(30, 0.001),  # illustrative rate in Sv/year
        ExposureSegment(50, 0.002),
    ],
    log_dose_rate_sigma=0.25,  # shared multiplicative uncertainty (log sigma)
)
fig, ax, results = required_shielding_mass_vs_target_dose(
    np.logspace(-2, -0.5, 50), assumptions
)
plt.show()
```

Dose-rate inputs are effective dose in Sv/year; segment durations must sum to
the resident lifetime (80 years by default). The default geometry encloses two
3.2-km-radius, 16-km-long cylinders including endcaps. See
`src/radiation.py` for model equations and the API's explicit assumptions.
For engineering design, replace the screening response with validated
species/energy-resolved particle transport and a selected radiation protection
quantity/standard.

The transport-backed workflow using public CRDB/Voyager 1 spectra and Geant4
(`QGSP_BIC_HP` via `geant4-pybind` or native C++) follows
[`docs/radiation_shielding_mass_estimation_plan.md`](docs/radiation_shielding_mass_estimation_plan.md).
Raw downloaded CRDB CSVs (`data/radiation/raw/`) and CMake build artifacts
(`radiation_transport/build/`) are gitignored and can be regenerated with:

```bash
uv run python scripts/fetch_cosmic_ray_spectra.py
uv run python scripts/plot_radiation_shielding.py
```

See [`radiation_transport/README.md`](radiation_transport/README.md) for
installing `geant4-pybind` (via `uv`), downloading Geant4 datasets, running the
MSL RAD cross-check, and regenerating `data/radiation/geant4_response_table.json`.

## Development Setup

This project uses [`uv`](https://docs.astral.sh/uv/) for Python environment and package management.

### Installation

If `uv` is not already installed on your system, install it via:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### Environment Setup

To create the virtual environment and install all dependencies (as locked in `uv.lock`):

```bash
uv sync
```

`uv` will automatically download and use the required Python version (Python 3.9) specified in `.python-version`.

### Running Tests and Linters

Run the test suite:
```bash
uv run pytest
```

Run linters:
```bash
uv run pylint src tests
uv run flake8 --count --statistics
```

### Jupyter Notebooks

To run the interactive notebooks:
```bash
uv run jupyter lab
```