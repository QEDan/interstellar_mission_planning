# Radiation Shielding Mass Estimate — Geant4 Transport Results

> **Scope & Standard of Evidence:** This report summarizes a story-supporting,
> one-significant-figure passive shielding estimate produced by a bounded
> **Geant4** slab/phantom transport calculation driven by public **CRDB /
> Voyager 1 LIS / AMS-02** measurements. It is **not** an engineering design,
> organ-weighted ICRP 103 effective dose calculation, or radiation-safety
> certification.

Related files:
* Plan: [`docs/radiation_shielding_mass_estimation_plan.md`](radiation_shielding_mass_estimation_plan.md)
* Plot: [`images/shielding_mass_vs_dose.png`](../images/shielding_mass_vs_dose.png)
* Transport tables: [`data/radiation/geant4_response_table.json`](../data/radiation/geant4_response_table.json)
* MSL RAD validation: [`data/radiation/msl_rad_check.json`](../data/radiation/msl_rad_check.json)
* Input spectra & provenance: [`data/radiation/crdb_spectra.json`](../data/radiation/crdb_spectra.json), [`data/radiation/metadata.json`](../data/radiation/metadata.json)

---

## 1. Headline Estimate (Passive Added Mass Only)

Assumptions for the baseline scenario (per the agreed plan):
* **Mission:** 2,171-year voyage to Proxima Centauri at ~600 km/s (`0.002c`), isotropic interstellar GCR field (no bow-only GCR shield credit).
* **Resident exposure:** 80-year chronic GCR exposure; targets are `1 Sv` (nominal) and `2 Sv` (fallback) dose-equivalent proxy (`ICRP 60 Q(L_inf)` in a `2 cm` `G4_WATER` slab phantom).
* **Protected-zone geometry:** **10%** of both cylinders' combined outer surface area including endcaps (`2 × r=3,200 m, L=16,000 m`, full area `7.721 × 10⁸ m²` → protected area **`7.721 × 10⁷ m²`**).
* **Credited existing materials (not counted in *added* mass):** `2.7006 × 10⁷ kg` water (`0.035 g/cm²` at 10%) plus discounted regolith `1.28 × 10¹⁰ kg` (`16.58 g/cm²` at 10%); total baseline `16.61 g/cm²`.
* **Active magnetic shielding:** **not credited**; active coil, cryogenic, power, and support-structure mass are **excluded** from the subtotal below.

| Target (80-yr dose equiv.) | Baseline case (10% area, disc. regolith + water, `G4_POLYETHYLENE`) | Rounded (1 sig fig) | Added thickness |
| --- | ---: | ---: | ---: |
| **`2 Sv` (fallback)** | `4.34 × 10¹¹ kg` nominal (`4.37 × 10¹¹ kg` conservative) | **`4 × 10¹¹ kg`** | `~6.0 m` (`+563 g/cm²`) |
| **`1 Sv` (nominal)** | *Not reached within simulated `[0, 600] g/cm²` range* (`1.80 Sv` nom / `1.83 Sv` cons at `600 g/cm²`) | **Infeasible ≤ 600 g/cm²** | `> 6.4 m` (`> 600 g/cm²`) |

For comparison, **`LUNAR_REGOLITH_PROXY`** (`1,800 kg/m³`) alone does **not** reach `2 Sv` within `600 g/cm²` (`3.13 Sv` nominal / `3.20 Sv` conservative at `600 g/cm²`).

---

## 2. Sensitivity Matrix (`2 Sv` Fallback Target, `G4_POLYETHYLENE`)

All values below are **added passive polyethylene mass** in kg (rounded to 1 significant figure; raw values in parentheses). Crediting existing water/regolith uses the baseline mass inside the stack (`total_x = baseline_x + added_x`), never as a direct dose subtraction.

| Protected-zone area fraction | Protected area (`m²`) | Credited inventory | Baseline (`g/cm²`) | Added `g/cm²` (nom / cons) | Added passive mass (nom / cons) |
| :---: | :---: | --- | ---: | ---: | ---: |
| **5%** | `3.86 × 10⁷` | None (+ water) | `0.07` | `579 / 583` | **`2 × 10¹¹ kg`** (`2.24e11 / 2.25e11`) |
| **5%** | `3.86 × 10⁷` | Discounted regolith + water | `33.23` | `546 / 549` | **`2 × 10¹¹ kg`** (`2.11e11 / 2.12e11`) |
| **5%** | `3.86 × 10⁷` | Gross regolith + water | `331.64` | `248 / 251` | **`1 × 10¹¹ kg`** (`9.56e10 / 9.69e10`) |
| **10%** | `7.72 × 10⁷` | None (+ water) | `0.03` | `579 / 583` | **`4 × 10¹¹ kg`** (`4.47e11 / 4.50e11`) |
| **10%** | `7.72 × 10⁷` | Discounted regolith + water | `16.61` | `563 / 566` | **`4 × 10¹¹ kg`** (`4.34e11 / 4.37e11`) |
| **10%** | `7.72 × 10⁷` | Gross regolith + water | `165.82` | `413 / 417` | **`3 × 10¹¹ kg`** (`3.19e11 / 3.22e11`) |
| **20%** | `1.54 × 10⁸` | None (+ water) | `0.02` | `579 / 583` | **`9 × 10¹¹ kg`** (`8.95e11 / 9.00e11`) |
| **20%** | `1.54 × 10⁸` | Discounted regolith + water | `8.31` | `571 / 574` | **`9 × 10¹¹ kg`** (`8.82e11 / 8.87e11`) |
| **20%** | `1.54 × 10⁸` | Gross regolith + water | `82.91` | `496 / 500` | **`8 × 10¹¹ kg`** (`7.67e11 / 7.72e11`) |

Overall sensitivity span for the `2 Sv` fallback target: **`1 × 10¹¹ kg` to `9 × 10¹¹ kg`** (dominated by the protected-zone area fraction and gross vs. discounted regolith credit, rather than spectrum error bars). Note that `1 Sv` is infeasible within `[0, 600] g/cm²` for every case above.

*(For context against the ship's existing mass accounting, the notebook payload baseline is `6.6 × 10¹⁰ kg`; added passive shielding at `2 Sv` exceeds that baseline even in the optimistic `5%` / gross-regolith case unless active deflection or a higher dose tolerance is used. Keep this subtotal separate until mission accounting is deliberately revised.)*

---

## 3. Transport Simulation Breakdown & Physics

Simulation configuration:
* **Engine:** Geant4 `$Name: geant4-11-05 [MT]$` via `geant4-pybind==0.1.4`
* **Physics list & cuts:** `QGSP_BIC_HP` (`G4NDL4.7.1`), `2 mm` default production cut
* **Geometry:** Normal incidence (compact spherical-shell idealization) into a shield slab + `2 cm` `G4_WATER` scoring slab with `G4VSensitiveDetector`
* **Incident species:** `H`, `He`, `C`, `O`, `Fe` (7 log-spaced bins in `[0.05, 100] GeV/n`; `300` base events/job scaled down for heavy ions / high-energy tail)
* **Spectrum SHA-256:** `83009c613031053abfcba3538ed43b4a40193acf497b45687996daca210f490e` (`crdb_spectra.json`: Voyager 1 LIS Cummings et al. 2016 at low energy + AMS-02 `>= 10 GeV/n`)

### `G4_POLYETHYLENE` (`940 kg/m³`) — Nominal Spectrum

| `x` (`g/cm²`) | Absorbed `D` (`Gy/yr`) | Dose equiv. `H` (`Sv/yr`) | 80-yr `H` (`Sv`) | `Q_eff` | Primary | Neutron | Fragment | Photon/`e±` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0` | `0.427` | `1.295 ± 0.019` | `103.6 ± 1.5` | `3.03` | `89.6%` | `0.6%` | `9.5%` | `0.3%` |
| `1` | `0.465` | `1.171 ± 0.027` | `93.7 ± 2.1` | `2.52` | `80.0%` | `1.6%` | `17.8%` | `0.5%` |
| `3` | `0.525` | `0.844 ± 0.039` | `67.5 ± 3.1` | `1.61` | `65.8%` | `3.9%` | `29.5%` | `0.7%` |
| `10` | `0.261` | `0.460 ± 0.021` | `36.8 ± 1.7` | `1.76` | `46.1%` | `8.5%` | `43.7%` | `1.7%` |
| `30` | `0.333` | `0.478 ± 0.026` | `38.2 ± 2.0` | `1.43` | `39.8%` | `16.2%` | `40.3%` | `3.7%` |
| `100` | `0.156` | `0.273 ± 0.022` | `21.8 ± 1.8` | `1.75` | `5.2%` | `31.6%` | `49.6%` | `13.7%` |
| `300` | `0.069` | `0.105 ± 0.006` | `8.38 ± 0.51` | `1.51` | `0.2%` | `36.5%` | `31.9%` | `31.4%` |
| `600` | `0.012` | `0.022 ± 0.004` | `1.80 ± 0.30` | `1.80` | `0.0%` | **`52.1%`** | `21.2%` | `26.7%` |

### `LUNAR_REGOLITH_PROXY` (`1,800 kg/m³`) — Nominal Spectrum

| `x` (`g/cm²`) | Absorbed `D` (`Gy/yr`) | Dose equiv. `H` (`Sv/yr`) | 80-yr `H` (`Sv`) | `Q_eff` | Primary | Neutron | Fragment | Photon/`e±` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0` | `0.427` | `1.295 ± 0.019` | `103.6 ± 1.5` | `3.03` | `89.6%` | `0.6%` | `9.5%` | `0.3%` |
| `1` | `0.450` | `1.242 ± 0.036` | `99.3 ± 2.9` | `2.76` | `83.1%` | `1.2%` | `15.3%` | `0.4%` |
| `3` | `0.510` | `0.928 ± 0.040` | `74.3 ± 3.2` | `1.82` | `68.1%` | `3.0%` | `28.3%` | `0.6%` |
| `10` | `0.287` | `0.803 ± 0.037` | `64.2 ± 2.9` | `2.80` | `62.5%` | `4.2%` | `32.2%` | `1.1%` |
| `30` | `0.311` | `0.467 ± 0.022` | `37.3 ± 1.8` | `1.50` | `37.2%` | `17.9%` | `40.9%` | `4.0%` |
| `100` | `0.171` | `0.307 ± 0.014` | `24.6 ± 1.1` | `1.79` | `5.8%` | `43.3%` | `36.6%` | `14.4%` |
| `300` | `0.083` | `0.164 ± 0.009` | `13.1 ± 0.7` | `1.97` | `0.5%` | `50.9%` | `29.9%` | `18.8%` |
| `600` | `0.017` | `0.039 ± 0.003` | `3.13 ± 0.27` | `2.36` | `0.1%` | **`63.0%`** | `22.1%` | `14.7%` |

*(Conservative `+1σ` spectrum values are ~2–8% higher across the grid; full rows are stored in [`geant4_response_table.json`](../data/radiation/geant4_response_table.json).)*

### Physical Takeaways
1. **Primary ions vanish, secondaries take over:** Unshielded exposure is `89.6%` primary ions (`Q = 3.03`, driven by `Fe`/`O` HZE ions). By `100 g/cm²`, primary ions contribute only `~5–6%`, and by `600 g/cm²` essentially **`0%`**.
2. **Secondary neutrons govern thick shields:** Neutron-induced dose equivalent climbs from `0.6%` at `0 g/cm²` to **`52.1%`** in polyethylene and **`63.0%`** in regolith at `600 g/cm²`. This drives regolith's quality factor back up (`1.50 → 2.36`) and explains why hydrogen-rich polyethylene achieves **`1.74×` lower dose equivalent** than regolith at identical areal density (`1.80 Sv` vs `3.13 Sv`).
3. **Non-monotonic buildup at thin shields:** Absorbed dose rises from `0.427 Gy/yr` (`0 g/cm²`) to `0.525 Gy/yr` (`3 g/cm²` polyethylene) due to early nuclear fragmentation before dropping sharply once low-energy Voyager 1 particles stop. The slight `36.8 → 38.2 Sv` bump between `10` and `30 g/cm²` polyethylene lies within Monte Carlo statistical uncertainty (`±1.7–2.0 Sv`).

---

## 4. Validation Checks

### Bethe-Bloch & ICRP 60 `Q(L)` Sanity Check (`1.0 GeV/n` in `G4_WATER`)
| Ion | Analytic `Z² × 2.21` (`MeV·cm²/g`) | Geant4 `dE/dx_eff` (`MeV·cm²/g`) | Analytic `Q(L)` | Geant4 `Q_eff` |
| --- | ---: | ---: | ---: | ---: |
| `H` (`Z=1`) | `2.21` | `2.29` | `1.00` | `1.03` |
| `He` (`Z=2`) | `8.84` | `9.25` | `1.00` | `1.18` |
| `C` (`Z=6`) | `79.6` | `77.80` | `1.00` | `1.03` |
| `O` (`Z=8`) | `141.4` | `141.44` | `2.31` | `2.34` |
| `Fe` (`Z=26`) | `1,494` | `1,459.18` | `24.8` | `23.14` |
| `Fe` (`0.2 GeV/n`) | `~4,100` | `4,061.92` | `14.9` | `14.74` |

### MSL RAD Mars-Cruise Cross-Check (`18 g/cm² G4_Al`, AMS-02 `1 AU`)
| Metric | Simulated (`QGSP_BIC_HP`) | Measured (Zeitlin et al. 2013) | Ratio (sim / meas) |
| --- | ---: | ---: | ---: |
| Absorbed dose rate | `0.246 mGy/day` | `0.48 mGy/day` | **`0.51×`** |
| Dose equivalent rate | `0.517 mSv/day` | `1.84 ± 0.33 mSv/day` | **`0.28×`** |
| Quality factor `Q` | `2.10` | `3.82` | `0.55×` |

The factor of `~2×` (absorbed dose) to `~3.5×` (dose equivalent) shortfall is expected and consistent at order-of-magnitude level because the simulation includes only 5 species (`H, He, C, O, Fe` — omitting `Ne, Mg, Si, S, Ca, Ni`, etc., which disproportionately raise `Q`), starts AMS-02 at `0.5 GeV/n`, omits the 5 small SEP events during MSL cruise, and uses uniform `18 g/cm²` Al instead of MSL's asymmetric spacecraft shielding with thinner solid-angle windows.

---

## 5. Key Caveats & Omissions

* **Dose quantity proxy:** Reports `ICRP 60 Q(L_inf)` dose equivalent in a `2 cm` `G4_WATER` slab phantom — not organ-weighted ICRP 103 effective dose. Body self-shielding (`~10–15 g/cm²` tissue) is not credited, which is slightly conservative.
* **Credited regolith approximation:** Crediting regolith onto the `G4_POLYETHYLENE` curve treats regolith mass as polyethylene-equivalent areal density rather than simulating a true two-layer `regolith + polyethylene` stack. That difference is minor for `16.6 g/cm²` discounted regolith (`~3%` of `580 g/cm²`), and optimistic for the `166 g/cm²` gross regolith case. The uncredited (`none`) rows give the strict upper bound.
* **Spectral gap & species truncation:** A log-log bridge spans the energy gap between Voyager 1 HET upper bins (`~0.12–0.57 GeV/n`) and AMS-02 (`>= 10 GeV/n`). Intermediate heavy ions (`Z = 3–25` except `C, O`), electrons/positrons, and energies `> 100 GeV/n` are omitted, meaning true unshielded interstellar dose is somewhat higher than `104 Sv`.
* **Geometry:** Normal incidence onto a planar slab models a uniform spherical shell around the protected zone (slightly conservative compared to a flat infinite wall with longer slant paths).
* **Excluded scenarios:** Solar-particle events, departure/arrival heliospheric phases, impact armor, hailstone incident, and active magnetic shielding (plus its hardware/power/cryogenic mass) are excluded.

---

## 6. References

* Allison, J., et al. (2016). Recent developments in Geant4. *Nucl. Instrum. Methods Phys. Res. A* 835, 186–225.
* Cummings, A. C., et al. (2016). Galactic Cosmic Rays in the Local Interstellar Medium: Voyager 1 Observations and Model Results. *ApJ* 831, 18. https://doi.org/10.3847/0004-637X/831/1/18
* Zeitlin, C., et al. (2013). Measurements of Energetic Particle Radiation in Transit to Mars on the Mars Science Laboratory. *Science* 340, 1080–1084. https://doi.org/10.1126/science.1235989
* Maurin, D., et al. (2014, 2020, 2023). Cosmic-Ray Data Base (CRDB). https://lpsc.in2p3.fr/crdb/
