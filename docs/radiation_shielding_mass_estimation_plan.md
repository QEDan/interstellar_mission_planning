# Radiation Shielding Mass Estimate Plan

## Purpose and standard of evidence

Produce a **quantitatively plausible, one-significant-figure estimate** of the
generation ship's added radiation-shield mass for the planned voyage. This is a
story-supporting estimate, not a detailed engineering design or a safety
certification. The shield does not need a detailed plot description.

Use real, publicly downloadable measurements and established particle
interaction physics where these materially affect the answer. Keep the model
small: a few incident particle species, a small set of shielding layouts, and
coarse areal-density steps are sufficient. State broad assumptions and give a
plausible range if they dominate the answer; do not imply precision that the
inputs cannot support.

The narrative design assumption is that expert designers, centuries from now,
have aggressively reduced shielding mass by concentrating protection around
residential and work areas, arranging available water and regolith as shielding,
using advanced hydrogen-rich materials, and considering magnetic deflection.
Treat this as a design-space assumption, not evidence that a particular
magnetic system removes a known fraction of dose.

## Agreed mission assumptions

* Planned 2,171-year journey to Proxima Centauri; cruise speed is about
  600 km/s (0.002c).
* Assess chronic galactic cosmic-ray (GCR) exposure for a representative
  80-year resident, with lifetime effective-dose targets of 1 Sv (nominal) and
  2 Sv (fallback).
* The 80-year target is a story/design assumption, not a sourced medical
  population standard.
* Exclude the hailstone incident and impact armor; the mission proceeds as
  planned. Solar-particle events and detailed departure/arrival exposure can
  be excluded from this first estimate, with that omission stated.
* Treat the interstellar GCR field as approximately isotropic. At 600 km/s,
  do not assume a useful bow-only GCR shield.
* Existing ship materials can be rearranged and credited against the passive
  radiation shield. They remain part of payload mass, but are free only in the
  **added shielding mass** subtotal.
* Keep any active field hardware, power, cooling, and support structure
  separate from added passive shielding mass. Report whether the headline
  estimate includes or excludes those components.

## Public inputs and references

Use these sources without accounts, institutional access, or special
permissions:

1. **Cosmic-Ray Data Base (CRDB)** — https://lpsc.in2p3.fr/crdb/ and its
   public Python client, https://pypi.org/project/crdb/. It contains published,
   species-resolved charged cosmic-ray measurements, including fluxes and
   experiment metadata. Query proton, helium, and (if practical) CNO/iron
   measurements; retain energy bins, units, statistical/systematic errors,
   experiment, and reference. CRDB is a data source, not a dose or shielding
   solver. Cite the CRDB paper and the underlying experiments when publishing
   the estimate; the database's “How to cite” page identifies current citation
   guidance.
2. **Voyager 1 local interstellar spectra** — Cummings et al. (2016),
   “Galactic Cosmic Rays in the Local Interstellar Medium: Voyager 1
   Observations and Model Results,” *The Astrophysical Journal* 831, 18,
   https://doi.org/10.3847/0004-637X/831/1/18. Use the low-energy proton and
   helium observations to constrain the local interstellar spectrum (LIS), not
   an Earth spectrum altered by solar modulation. Published data are also
   indexed in CRDB; if a machine-readable table is not exposed there, use the
   paper's openly available tables/data products and record the source.
3. **Mars Science Laboratory Radiation Assessment Detector (MSL RAD) cruise
   measurement** — Zeitlin et al. (2013), “Measurements of Energetic Particle
   Radiation in Transit to Mars on the Mars Science Laboratory,” *Science*
   340, 1080–1084, https://doi.org/10.1126/science.1235989. Use the reported
   cruise dose and its spacecraft shielding as an independent order-of-magnitude
   check, not as an unshielded interstellar dose or a direct 80-year
   extrapolation. MSL RAD data are publicly archived at the NASA Planetary Data
   System Geosciences Node: https://pds-geosciences.wustl.edu/missions/msl/rad/.
4. **Geant4** — https://geant4.web.cern.ch/ — public open-source particle
   transport toolkit. Use a small, documented slab/phantom calculation only if
   installation and physics configuration can be kept bounded. Select and
   record a hadronic physics list and production cuts appropriate to
   GeV/nucleon cosmic rays and secondary neutrons. Cite the Geant4 reference
   papers and version used.

CRDB data collected near Earth are solar-modulated. Prefer Voyager LIS data at
low energies and high-energy CRDB measurements where modulation is small. Do
not naively join incompatible energy conventions or add measurements with
different units. Use a published LIS parameterization to bridge sparse bins
only where necessary, and show that choice as an assumption. Do not require
NASA OLTARIS accounts, proprietary databases, or permissioned data in the
workflow.

## Shield geometry and credited mass

Do not begin with a uniform shell over every square metre of both cylinders.
That conflicts with the mass-efficient narrative premise. Use a deliberately
coarse two-zone geometry:

* **Protected zone:** occupied residential and working volumes where people
  spend most of their time. Model an approximately spherical/compact protected
  volume with a multi-directional surrounding layer. It is a deliberately
  optimized idealization, not a final habitat layout.
* **Unprotected/reduced-protection zone:** low-occupancy, agricultural,
  machinery, storage, and circulation regions. Credit the shielding along
  actual paths from the exterior to residents; do not assume that an external
  layer around an empty cylinder protects a resident if the mass is not between
  that resident and space.

For a first-pass geometry, assume compact residential/work bunkers need new
continuous shielding over **10% of the cylinders' combined outer area**
(including endcaps); bracket this with 5% and 20% area cases. These are
deliberately broad story assumptions, not measurements of the actual floor
plan. Apply isotropic exposure from all directions to each protected volume;
do not treat the 10% area assumption as a bow shield or as shielding the whole
habitat. Use one representative occupied location per zone rather than
building a detailed occupancy map.

Inventory what can reasonably be moved into those paths:

* Mission Specs lists 27,006,000 kg of water. If spread over both cylinders'
  full enclosure area (about 7.72e8 m2), this is only 0.035 kg/m2
  (0.0035 g/cm2), effectively negligible; concentrating it around occupied
  space is more useful.
* The wiki mass breakdown lists regolith as 1.28e11 kg gross, discounted to
  1.28e10 kg by an unsupported 90% reduction. Keep both as explicit
  availability cases until resolved. Spread over full cylinder area, they
  correspond to about 16.6 g/cm2 and 1.66 g/cm2, respectively. Concentration
  around a smaller protected zone increases the available areal density in
  proportion to the reciprocal of that zone's area fraction.
* Do not count the same material twice as soil, structure, water, and shield.
  Record the assumed credited mass and the fraction/geometry in which it is
  placed.
* A hydrogen-rich advanced material (e.g. polyethylene-like) may be considered
  for any added passive layer. Do not claim its benefit from density alone:
  secondary neutrons and nuclear fragments must be included in the response.
* Advanced future materials can plausibly reduce support/containment mass and
  make it easier to place shielding efficiently. Do not assume they evade the
  particle-interaction areal density needed for dose reduction without
  transport evidence.

## Minimal calculation workflow

1. **Build an incident spectrum.** Download or query CRDB data for protons and
   helium, plus a representative heavy-ion group if usable data are available.
   Use Voyager LIS measurements at low energy and a documented high-energy
   spectrum; retain energy per nucleon, differential-flux units, uncertainties,
   experiment, and citations. Convert all spectra to one consistent
   differential-fluence convention. Treat the GCR angular distribution as
   isotropic. Make one nominal spectrum and one conservative envelope from
   measurement/model uncertainty; avoid elaborate time-dependent solar
   modulation for interstellar cruise.
2. **Calculate dose versus areal density.** Use Geant4 in a thin-slab geometry
   with a simple water/polyethylene-rich tissue phantom behind layers of
   credited regolith/water and added candidate material. Score primary and
   secondary species (especially neutrons and light fragments) and energy
   deposition in the phantom. Simulate a small logarithmic grid of total
   areal densities, such as 0, 1, 3, 10, 30, and 100 g/cm2, and interpolate
   only between simulated points. A coarse, documented material mixture is
   enough for a one-significant-figure estimate.
3. **Convert transport output to the selected dose quantity.** Calculate
   absorbed dose in tissue from deposited energy/mass. Convert to an
   effective-dose approximation using a cited, publicly accessible fluence-to-
   dose or radiation-quality convention; record the convention and its
   limitations. If an openly accessible set of organ/tissue weighting data is
   unavailable, report dose equivalent or absorbed dose as a proxy and state
   that it is not strictly effective dose. Do not silently label Gy as Sv.
4. **Check order of magnitude.** Compare the simulated dose behind the
   approximate MSL RAD cruise shielding to the published MSL RAD cruise
   measurement, accounting for its solar-cycle epoch and geometry. Agreement
   need only be at order-of-magnitude level for this story estimate. A large
   discrepancy means review the spectrum, units, geometry, and transport
   setup; do not tune arbitrary attenuation coefficients to force agreement.
5. **Credit existing material and find minimum added mass.** Evaluate each
   protected-zone scenario using the already-available water/regolith as
   baseline layers. Increase added passive areal density until the 80-year
   integrated resident dose is at or below 1 Sv. If no plausible configuration
   reaches 1 Sv, repeat at 2 Sv and report whether either target is infeasible.
   Calculate added passive mass from the simulated areal density and the
   protected-zone geometry, not the entire cylinder area by default.
6. **Assess active magnetic shielding as a bounded sensitivity case.** Do not
   simply subtract “all charged-particle dose.” Either model a stated field,
   dimensions, and particle trajectories/rigidity cutoff, or show passive-only
   results as the supported baseline and a clearly labeled optimistic active
   shielding scenario. Include neutrons and photons, which a static magnetic
   field does not deflect. Keep coil/cryogenic/power-system mass separate
   unless a plausible system design supports including it.
7. **Report a rounded estimate.** Give one significant figure for added
   passive shielding mass, plus a range spanning the gross versus discounted
   regolith inventory and nominal versus conservative spectrum. State the
   assumed occupied-zone area/shape, material mixture, dose target, credited
   existing mass, whether active-shielding credit was applied, and omitted
   active-system mass. Keep this mass separate from the total payload update
   until mission accounting is deliberately revised.

## Software implementation

Implement this in `src/radiation.py` and focused helper modules if necessary.
Keep the current illustrative `ShieldMaterial` response only as a fallback for
API/plot examples; never mix its coefficients into a result labeled
CRDB/Geant4-based.

Suggested bounded implementation:

* Add `scripts/fetch_cosmic_ray_spectra.py` to retrieve selected public CRDB
  datasets using the official public client or documented export interface.
  Save raw and normalized CSV/JSON under `data/radiation/`, with retrieval
  date, query, units, experiment IDs, reference, and checksum in a small
  metadata file. Make the script fail clearly if the public endpoint/schema is
  unavailable; do not silently substitute fabricated data.
* Add a normalized spectrum data structure and unit/energy-bin validation.
  Keep spectrum import separate from transport and dose conversion.
* Add a small Geant4 input/model under `radiation_transport/` or a reproducible
  script that generates dose-response results for discrete material stacks.
  Record Geant4 version, physics list, cuts, geometry, seed, species, and
  scoring quantity. Do not add a Python dependency that pretends to provide
  Geant4 physics.
* Add a response table loader and calculation that interpolates dose against
  areal density, applies the 80-year exposure and dose target, models credited
  existing material as part of the shield stack (not as a simple dose
  subtraction), and solves for minimum added shield mass. Preserve a
  non-monotonic response if transport predicts one; do not force exponential
  attenuation or monotone dose.
* Update `scripts/plot_radiation_shielding.py` to plot only data-backed dose
  responses and visibly distinguish nominal/conservative assumptions and
  infeasible targets. Label the x-axis as 80-year effective dose (or the proxy
  actually calculated) and the y-axis as **added passive shield mass**, not
  total payload or combined active/passive system mass.
* Add focused tests for units/conversions, geometry/area scaling, crediting
  existing material without double counting, interpolation/root finding,
  non-monotonic curves, infeasible 1 Sv/2 Sv targets, and metadata handling.
  Add a small checked-in fixture only from publicly licensed/source-cited data;
  tests must not require network access or Geant4 installation.

## Exit criteria

The estimate is ready for use in the mission notebook when:

* The source spectra and the MSL cross-check are traceable to public data and
  their units and limitations are documented.
* The credited water/regolith inventory and protected-zone assumption are
  explicit, with no double counting.
* The dose calculation accounts for secondary particles and is checked against
  the independent cruise measurement at order-of-magnitude level.
* The model reports added passive shield mass at 1 Sv and, if needed, 2 Sv,
  rounded to one significant figure, with a short sensitivity range.
* Active shielding is either modeled with explicit field assumptions or
  presented only as an optimistic, unquantified sensitivity; no arbitrary
  “charged radiation removed” percentage is treated as established fact.
* The result is described as a plausible scenario, not as validated spacecraft
  radiation-safety engineering.
