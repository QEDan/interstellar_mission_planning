"""Run Geant4 cosmic-ray slab/phantom transport via ``geant4-pybind``.

Uses the ``geant4-pybind`` environment installed at ``~/software/geant4``.
Computes absorbed dose rate (Gy/yr) and ICRP 60 Q(L_inf) dose-equivalent rate
(Sv/yr) in a ``G4_WATER`` scoring slab behind configurable baseline and added
passive shield layers, with primary / neutron / fragment / photon breakdowns.

Each slab thickness initializes a single ``G4RunManager`` in its own clean
subprocess (reusing the initialized ``QGSP_BIC_HP`` tables across all species
and energies for that slab) to keep runs fast and avoid ``geant4-pybind``
multi-RunManager teardown issues.

Never fabricates physics results. Fails clearly if ``geant4_pybind`` is missing.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]

try:
    import geant4_pybind as g4
except ImportError as exc:  # pragma: no cover - runtime guard
    raise ImportError(
        "geant4_pybind is not available in this Python environment. "
        "Run this script with `~/software/geant4/bin/python`."
    ) from exc


def _load_radiation_data():
    """Load src/radiation_data.py directly without triggering src/__init__.py imports."""
    mod_path = REPO_ROOT / "src" / "radiation_data.py"
    spec = importlib.util.spec_from_file_location("radiation_data", mod_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {mod_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["radiation_data"] = module
    spec.loader.exec_module(module)
    return module


_rad_data = _load_radiation_data()
SECONDS_PER_JULIAN_YEAR = _rad_data.SECONDS_PER_JULIAN_YEAR
build_lis_envelope = _rad_data.build_lis_envelope
load_crdb_spectra_bundle = _rad_data.load_crdb_spectra_bundle
sha256_file = _rad_data.sha256_file

MEV_TO_J = 1.602176634e-13
DEFAULT_SPECTRA_PATH = REPO_ROOT / "data" / "radiation" / "crdb_spectra.json"
DEFAULT_OUTPUT_PATH = REPO_ROOT / "data" / "radiation" / "geant4_response_table.json"
DEFAULT_GRID_G_PER_CM2 = (0.0, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0)
DEFAULT_SPECIES = ("H", "He", "C", "O", "Fe")
SPECIES_Z_A = {
    "H": (1, 1),
    "He": (2, 4),
    "C": (6, 12),
    "O": (8, 16),
    "Fe": (26, 56),
}


def icrp60_q_from_let(let_kev_per_um: float) -> float:
    """Return ICRP 60 radiation quality factor Q(L) for unrestricted LET in water."""
    if let_kev_per_um < 10.0:
        return 1.0
    if let_kev_per_um <= 100.0:
        return 0.32 * let_kev_per_um - 2.2
    return 300.0 / math.sqrt(let_kev_per_um)


def build_material(name: str):
    """Build a Geant4 material by NIST name or repo proxy definition."""
    nist = g4.G4NistManager.Instance()
    if name == "LUNAR_REGOLITH_PROXY":
        existing = g4.G4Material.GetMaterial(name, False)
        if existing is not None:
            return existing
        reg = g4.G4Material(name, 1.8 * g4.g / g4.cm3, 5)
        reg.AddMaterial(nist.FindOrBuildMaterial("G4_SILICON_DIOXIDE"), 0.45)
        reg.AddMaterial(nist.FindOrBuildMaterial("G4_ALUMINUM_OXIDE"), 0.15)
        reg.AddMaterial(nist.FindOrBuildMaterial("G4_FERROUS_OXIDE"), 0.15)
        reg.AddMaterial(nist.FindOrBuildMaterial("G4_CALCIUM_OXIDE"), 0.15)
        reg.AddMaterial(nist.FindOrBuildMaterial("G4_MAGNESIUM_OXIDE"), 0.10)
        return reg
    mat = nist.FindOrBuildMaterial(name)
    if mat is None:
        raise ValueError(f"Unknown Geant4 material: {name!r}")
    return mat


class MutableRunConfig:
    """Mutable job specification and tallies shared across Geant4 user actions."""

    def __init__(self, incidence: str = "normal"):
        self.species = "H"
        self.energy_gev_per_n = 1.0
        self.incidence = incidence
        self.start_z = 0.0
        self.phantom_lv = None
        self.phantom_mat = None
        self.em_calc = None
        self.reset_scores()

    def reset_scores(self) -> None:
        """Clear accumulated scoring tallies before a new BeamOn."""
        self.total_edep_mev = 0.0
        self.total_eq_edep_mev = 0.0
        self.primary_edep_mev = 0.0
        self.primary_eq_mev = 0.0
        self.neutron_edep_mev = 0.0
        self.neutron_eq_mev = 0.0
        self.fragment_edep_mev = 0.0
        self.fragment_eq_mev = 0.0
        self.photon_edep_mev = 0.0
        self.photon_eq_mev = 0.0
        self.event_edep_mev = 0.0
        self.event_eq_mev = 0.0
        self.sum_event_edep_sq = 0.0
        self.sum_event_eq_sq = 0.0


class DynamicSlabDetector(g4.G4VUserDetectorConstruction):
    """Layered slab shield + ``G4_WATER`` scoring phantom."""

    def __init__(
        self,
        layers: Sequence[Tuple[str, float]],
        phantom_thickness_cm: float = 2.0,
        xy_half_cm: float = 200.0,
    ):
        super().__init__()
        self.layers = [(mat, thick) for mat, thick in layers if thick > 0.0 and mat != "none"]
        self.phantom_thickness_cm = phantom_thickness_cm
        self.xy_half_cm = xy_half_cm
        self.phantom_lv = None
        self.phantom_mat = None
        self.start_z = 0.0
        self.phantom_areal_g_cm2 = 0.0

    def Construct(self):  # pylint: disable=invalid-name
        """Build the world, shield slabs, and water phantom."""
        world_mat = build_material("G4_Galactic")
        self.phantom_mat = build_material("G4_WATER")
        xy_half = self.xy_half_cm * g4.cm

        layer_specs = []
        total_shield_z = 0.0
        for mat_name, areal_g_cm2 in self.layers:
            mat = build_material(mat_name)
            rho_g_cm3 = mat.GetDensity() / (g4.g / g4.cm3)
            thick = (areal_g_cm2 / rho_g_cm3) * g4.cm
            layer_specs.append((mat_name, mat, thick))
            total_shield_z += thick

        phantom_thick = self.phantom_thickness_cm * g4.cm
        total_z = total_shield_z + phantom_thick
        world_box = g4.G4Box(
            "World",
            xy_half + 20.0 * g4.cm,
            xy_half + 20.0 * g4.cm,
            0.5 * total_z + 50.0 * g4.cm,
        )
        world_lv = g4.G4LogicalVolume(world_box, world_mat, "World")
        world_pv = g4.G4PVPlacement(
            None, g4.G4ThreeVector(0, 0, 0), world_lv, "World", None, False, 0
        )

        z_cursor = -0.5 * total_z
        for idx, (mat_name, mat, thick) in enumerate(layer_specs):
            box = g4.G4Box(f"Shield_{idx}", xy_half, xy_half, 0.5 * thick)
            lv = g4.G4LogicalVolume(box, mat, f"Shield_{idx}_{mat_name}")
            g4.G4PVPlacement(
                None,
                g4.G4ThreeVector(0, 0, z_cursor + 0.5 * thick),
                lv,
                f"Shield_{idx}",
                world_lv,
                False,
                idx,
            )
            z_cursor += thick

        phantom_box = g4.G4Box("Phantom", xy_half, xy_half, 0.5 * phantom_thick)
        self.phantom_lv = g4.G4LogicalVolume(phantom_box, self.phantom_mat, "Phantom")
        g4.G4PVPlacement(
            None,
            g4.G4ThreeVector(0, 0, z_cursor + 0.5 * phantom_thick),
            self.phantom_lv,
            "Phantom",
            world_lv,
            False,
            0,
        )
        self.start_z = -0.5 * total_z - 10.0 * g4.cm
        rho_water_g_cm3 = self.phantom_mat.GetDensity() / (g4.g / g4.cm3)
        self.phantom_areal_g_cm2 = rho_water_g_cm3 * self.phantom_thickness_cm
        return world_pv


class DynamicPrimaryGenerator(g4.G4VUserPrimaryGeneratorAction):
    """Generates normal or cosine-weighted isotropic cosmic-ray primaries."""

    def __init__(self, state: MutableRunConfig):
        super().__init__()
        self.state = state
        self.gun = g4.G4ParticleGun(1)
        self._particle_cache: Dict[str, Tuple[object, int]] = {}

    def _get_particle(self, species: str):
        if species not in self._particle_cache:
            ptable = g4.G4ParticleTable.GetParticleTable()
            if species in ("H", "proton"):
                self._particle_cache[species] = (ptable.FindParticle("proton"), 1)
            elif species in ("He", "alpha"):
                self._particle_cache[species] = (ptable.FindParticle("alpha"), 4)
            elif species in SPECIES_Z_A:
                z_num, a_num = SPECIES_Z_A[species]
                ion = g4.G4IonTable.GetIonTable().GetIon(z_num, a_num, 0.0)
                self._particle_cache[species] = (ion, a_num)
            else:
                raise ValueError(f"Unsupported species {species!r}")
        return self._particle_cache[species]

    def GeneratePrimaries(self, event):  # pylint: disable=invalid-name
        """Emit one primary particle."""
        particle, nucleons = self._get_particle(self.state.species)
        self.gun.SetParticleDefinition(particle)
        self.gun.SetParticleEnergy(self.state.energy_gev_per_n * nucleons * g4.GeV)
        self.gun.SetParticlePosition(g4.G4ThreeVector(0.0, 0.0, self.state.start_z))
        if self.state.incidence == "planar_isotropic":
            u_rand = g4.G4UniformRand()
            cos_theta = math.sqrt(u_rand)
            sin_theta = math.sqrt(1.0 - u_rand)
            phi = 2.0 * math.pi * g4.G4UniformRand()
            direction = g4.G4ThreeVector(
                sin_theta * math.cos(phi), sin_theta * math.sin(phi), cos_theta
            )
        else:
            direction = g4.G4ThreeVector(0.0, 0.0, 1.0)
        self.gun.SetParticleMomentumDirection(direction)
        self.gun.GeneratePrimaryVertex(event)


class PhantomSensitiveDetector(g4.G4VSensitiveDetector):
    """Sensitive detector attached ONLY to the ``G4_WATER`` phantom.

    By avoiding a global Python ``UserSteppingAction``, all thick-shield
    transport runs natively in compiled C++ Geant4 and Python is invoked only
    for energy deposits inside the scoring phantom (~20-50x faster).
    """

    def __init__(self, name: str, state: MutableRunConfig):
        super().__init__(name)
        self.state = state

    def ProcessHits(self, step, _history):  # pylint: disable=invalid-name
        """Score one step inside the water phantom."""
        edep_mev = step.GetTotalEnergyDeposit() / g4.MeV
        if edep_mev <= 0.0:
            return False
        track = step.GetTrack()
        pdef = track.GetDefinition()
        pdg = pdef.GetPDGEncoding()
        charge = pdef.GetPDGCharge()
        if abs(charge) < 1e-6 or abs(pdg) == 11 or pdg == 22:
            q_val = 1.0
        else:
            kin_e = max(step.GetPreStepPoint().GetKineticEnergy(), 1.0 * g4.keV)
            dedx = self.state.em_calc.ComputeElectronicDEDX(
                kin_e, pdef, self.state.phantom_mat
            )
            let_kev_um = dedx / (g4.keV / (1e-3 * g4.mm))
            q_val = icrp60_q_from_let(let_kev_um) if (
                math.isfinite(let_kev_um) and let_kev_um > 0.0
            ) else 1.0

        eq_mev = edep_mev * q_val
        self.state.total_edep_mev += edep_mev
        self.state.total_eq_edep_mev += eq_mev
        self.state.event_edep_mev += edep_mev
        self.state.event_eq_mev += eq_mev

        track_id = track.GetTrackID()
        if track_id == 1:
            self.state.primary_edep_mev += edep_mev
            self.state.primary_eq_mev += eq_mev
        else:
            creator = track.GetCreatorProcess()
            cname = str(creator.GetProcessName()) if creator is not None else ""
            if cname in ("neutronInelastic", "nCapture", "nFission") or (
                cname == "hadElastic"
                and pdg in (2212, 1000010020, 1000020040, 1000080160, 1000060120)
            ):
                self.state.neutron_edep_mev += edep_mev
                self.state.neutron_eq_mev += eq_mev
            elif pdg == 22 or abs(pdg) == 11:
                self.state.photon_edep_mev += edep_mev
                self.state.photon_eq_mev += eq_mev
            else:
                self.state.fragment_edep_mev += edep_mev
                self.state.fragment_eq_mev += eq_mev
        return True


class ScoringEventAction(g4.G4UserEventAction):
    """Tracks per-event dose variance."""

    def __init__(self, state: MutableRunConfig):
        super().__init__()
        self.state = state

    def BeginOfEventAction(self, _event):  # pylint: disable=invalid-name
        """Reset per-event tallies."""
        self.state.event_edep_mev = 0.0
        self.state.event_eq_mev = 0.0

    def EndOfEventAction(self, _event):  # pylint: disable=invalid-name
        """Accumulate event squared energy depositions."""
        self.state.sum_event_edep_sq += self.state.event_edep_mev**2
        self.state.sum_event_eq_sq += self.state.event_eq_mev**2


class ScoringActionInit(g4.G4VUserActionInitialization):
    """Registers Geant4 generator and event actions."""

    def __init__(self, state: MutableRunConfig):
        super().__init__()
        self.state = state

    def Build(self):  # pylint: disable=invalid-name
        """Attach actions."""
        self.SetUserAction(DynamicPrimaryGenerator(self.state))
        self.SetUserAction(ScoringEventAction(self.state))


def run_batch_for_layers(
    layers: Sequence[Tuple[str, float]],
    jobs: Sequence[dict],
    *,
    physics_list: str = "QGSP_BIC_HP",
    cut_mm: float = 1.0,
    seed: int = 42,
    incidence: str = "normal",
    phantom_thickness_cm: float = 2.0,
    xy_half_cm: float = 200.0,
) -> dict:
    """Initialize ONE Geant4 RunManager for ``layers`` and run all ``jobs``."""
    g4.HepRandom.setTheSeed(seed)
    run_manager = g4.G4RunManagerFactory.CreateRunManager(g4.G4RunManagerType.Serial)
    detector = DynamicSlabDetector(
        layers=layers, phantom_thickness_cm=phantom_thickness_cm, xy_half_cm=xy_half_cm
    )
    run_manager.SetUserInitialization(detector)

    physics_cls = getattr(g4, physics_list, None)
    if physics_cls is None:
        raise ValueError(f"Unknown Geant4 physics list in geant4_pybind: {physics_list!r}")
    physics = physics_cls()
    physics.SetDefaultCutValue(cut_mm * g4.mm)
    physics.SetVerboseLevel(0)
    run_manager.SetUserInitialization(physics)

    state = MutableRunConfig(incidence=incidence)
    run_manager.SetUserInitialization(ScoringActionInit(state))
    run_manager.Initialize()
    state.start_z = detector.start_z
    state.phantom_lv = detector.phantom_lv
    state.phantom_mat = detector.phantom_mat
    state.em_calc = g4.G4EmCalculator()
    sd = PhantomSensitiveDetector("PhantomSD", state)
    g4.G4SDManager.GetSDMpointer().AddNewDetector(sd)
    detector.phantom_lv.SetSensitiveDetector(sd)

    rho_t_kg_m2 = detector.phantom_areal_g_cm2 * 10.0
    results = []
    for idx, job in enumerate(jobs):
        g4.HepRandom.setTheSeed(seed + idx * 97)
        state.species = job["species"]
        state.energy_gev_per_n = float(job["energy_gev_per_n"])
        state.reset_scores()
        n_events = int(job["events"])
        jt0 = time.time()
        run_manager.BeamOn(n_events)
        sys.stderr.write(
            f"[worker] {job['species']:2s} E={job['energy_gev_per_n']:7.3f} GeV/n "
            f"n={n_events:4d} {time.time()-jt0:.2f}s\n"
        )
        sys.stderr.flush()

        mean_edep_mev = state.total_edep_mev / n_events
        mean_eq_mev = state.total_eq_edep_mev / n_events
        var_eq = max(0.0, (state.sum_event_eq_sq / n_events) - mean_eq_mev**2)
        sem_eq_mev = math.sqrt(var_eq / n_events)
        denom = state.total_eq_edep_mev if state.total_eq_edep_mev > 0.0 else 1.0
        results.append(
            {
                **job,
                "gy_per_primary_per_m2": (mean_edep_mev * MEV_TO_J) / rho_t_kg_m2,
                "sv_per_primary_per_m2": (mean_eq_mev * MEV_TO_J) / rho_t_kg_m2,
                "sv_sem_per_primary_per_m2": (sem_eq_mev * MEV_TO_J) / rho_t_kg_m2,
                "effective_q": mean_eq_mev / mean_edep_mev if mean_edep_mev > 0.0 else 0.0,
                "primary_eq_fraction": state.primary_eq_mev / denom,
                "neutron_eq_fraction": state.neutron_eq_mev / denom,
                "fragment_eq_fraction": state.fragment_eq_mev / denom,
                "photon_eq_fraction": state.photon_eq_mev / denom,
            }
        )

    return {
        "geant4_version": str(g4.G4Version),
        "phantom_areal_g_cm2": detector.phantom_areal_g_cm2,
        "results": results,
    }


def build_energy_quadrature(
    spectrum,
    e_min_gev_n: float = 0.05,
    e_max_gev_n: float = 100.0,
    n_energies: int = 8,
) -> List[Tuple[float, float, float]]:
    """Return ``(E_gev_n, flux_per_m2_s_sr_gev_n, dE_gev_n)`` on a log-spaced grid."""
    edges = np.geomspace(e_min_gev_n, e_max_gev_n, n_energies + 1)
    centers = np.sqrt(edges[:-1] * edges[1:])
    widths = np.diff(edges)
    e_data = spectrum.energies_gev_per_n()
    j_data = spectrum.fluxes()
    j_interp = np.exp(np.interp(np.log(centers), np.log(e_data), np.log(j_data)))
    return [
        (float(e_c), float(j_c), float(de))
        for e_c, j_c, de in zip(centers, j_interp, widths)
    ]


def _run_layer_subprocess(job_spec: dict) -> dict:
    """Execute one slab layer in a clean subprocess to isolate Geant4 lifecycle."""
    with tempfile.TemporaryDirectory() as tmpdir:
        spec_path = Path(tmpdir) / "spec.json"
        out_path = Path(tmpdir) / "out.json"
        spec_path.write_text(json.dumps(job_spec), encoding="utf-8")
        cmd = [
            sys.executable,
            __file__,
            "--mode", "worker",
            "--worker-spec", str(spec_path),
            "--worker-out", str(out_path),
        ]
        # Redirect verbose Geant4 physics-list banner to devnull; errors still fail.
        proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, check=False)
        if not out_path.exists():
            raise RuntimeError(
                f"Geant4 worker failed (rc={proc.returncode}):\n"
                f"{proc.stderr.decode('utf-8', errors='replace')[-2000:]}"
            )
        return json.loads(out_path.read_text(encoding="utf-8"))


def _aggregate_point(
    areal_x: float,
    worker_out: dict,
    quads_by_envelope: Dict[str, Dict[str, List[Tuple[float, float, float]]]],
    envelope: str,
    incidence: str,
) -> dict:
    """Fold Geant4 monoenergetic responses with one CRDB/Voyager spectrum envelope."""
    omega = 4.0 * math.pi if incidence == "normal" else 2.0 * math.pi
    lookup = {(r["species"], r["energy_idx"]): r for r in worker_out["results"]}
    total_gy_yr = 0.0
    total_sv_yr = 0.0
    total_var_sv_yr = 0.0
    prim_sv_yr = 0.0
    neut_sv_yr = 0.0
    frag_sv_yr = 0.0
    phot_sv_yr = 0.0

    for sp, quad in quads_by_envelope[envelope].items():
        for e_idx, (_, flux, de) in enumerate(quad):
            rec = lookup[(sp, e_idx)]
            fluence_yr = omega * SECONDS_PER_JULIAN_YEAR * flux * de
            gy_yr = rec["gy_per_primary_per_m2"] * fluence_yr
            sv_yr = rec["sv_per_primary_per_m2"] * fluence_yr
            sem_yr = rec["sv_sem_per_primary_per_m2"] * fluence_yr
            total_gy_yr += gy_yr
            total_sv_yr += sv_yr
            total_var_sv_yr += sem_yr**2
            prim_sv_yr += sv_yr * rec["primary_eq_fraction"]
            neut_sv_yr += sv_yr * rec["neutron_eq_fraction"]
            frag_sv_yr += sv_yr * rec["fragment_eq_fraction"]
            phot_sv_yr += sv_yr * rec["photon_eq_fraction"]

    return {
        "areal_density_g_per_cm2": float(areal_x),
        "dose_rate_sv_per_year": float(total_sv_yr),
        "absorbed_dose_rate_gy_per_year": float(total_gy_yr),
        "primary_dose_rate_sv_per_year": float(prim_sv_yr),
        "neutron_dose_rate_sv_per_year": float(neut_sv_yr),
        "fragment_dose_rate_sv_per_year": float(frag_sv_yr),
        "photon_dose_rate_sv_per_year": float(phot_sv_yr),
        "statistical_uncertainty_sv_per_year": float(math.sqrt(total_var_sv_yr)),
    }


def _make_worker_jobs(
    energy_centers_by_species: Dict[str, List[float]],
    events: int,
) -> List[dict]:
    jobs = []
    # Scale event counts inversely with shower multiplicity/energy tail so
    # statistical budget focuses on dominant dose contributors (H/He, 0.05-20 GeV/n).
    sp_scale = {"H": 1.0, "He": 0.5, "C": 0.25, "O": 0.25, "Fe": 0.12}
    for sp, energies in energy_centers_by_species.items():
        base = max(25, int(round(events * sp_scale.get(sp, 0.5))))
        for e_idx, e_val in enumerate(energies):
            if e_val >= 30.0:
                e_scale = 0.25
            elif e_val >= 10.0:
                e_scale = 0.5
            else:
                e_scale = 1.0
            n_ev = max(10 if sp == "Fe" else 20, int(round(base * e_scale)))
            jobs.append(
                {"species": sp, "energy_idx": e_idx, "energy_gev_per_n": e_val, "events": n_ev}
            )
    return jobs


def parse_args() -> argparse.Namespace:
    """Parse CLI options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=("selftest", "msl-check", "grid", "worker"), default="grid"
    )
    parser.add_argument("--worker-spec", type=Path, default=None)
    parser.add_argument("--worker-out", type=Path, default=None)
    parser.add_argument("--spectra", type=Path, default=DEFAULT_SPECTRA_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument(
        "--materials",
        nargs="+",
        default=["G4_POLYETHYLENE:940", "LUNAR_REGOLITH_PROXY:1800"],
        help="List of MATERIAL:DENSITY_KG_M3 entries.",
    )
    parser.add_argument("--envelopes", nargs="+", default=["nominal", "conservative"])
    parser.add_argument("--grid", type=float, nargs="+", default=list(DEFAULT_GRID_G_PER_CM2))
    parser.add_argument("--species", nargs="+", default=list(DEFAULT_SPECIES))
    parser.add_argument("--n-energies", type=int, default=8)
    parser.add_argument("--events", type=int, default=1500)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--physics-list", default="QGSP_BIC_HP")
    parser.add_argument("--cut-mm", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--incidence", choices=("normal", "planar_isotropic"), default="normal"
    )
    parser.add_argument("--phantom-thickness-cm", type=float, default=2.0)
    parser.add_argument("--al-shield-g-per-cm2", type=float, default=18.0)
    parser.add_argument(
        "--msl-output",
        type=Path,
        default=REPO_ROOT / "data" / "radiation" / "msl_rad_check.json",
    )
    return parser.parse_args()


def _run_worker(spec_path: Path, out_path: Path) -> None:
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    out = run_batch_for_layers(
        layers=spec["layers"],
        jobs=spec["jobs"],
        physics_list=spec["physics_list"],
        cut_mm=spec["cut_mm"],
        seed=spec["seed"],
        incidence=spec["incidence"],
        phantom_thickness_cm=spec["phantom_thickness_cm"],
        xy_half_cm=spec["xy_half_cm"],
    )
    out_path.write_text(json.dumps(out), encoding="utf-8")
    # Exit immediately after writing JSON to skip benign geant4-pybind GC teardown crashes.
    os._exit(0)  # pylint: disable=protected-access


def _run_selftest(args: argparse.Namespace) -> None:
    spec = {
        "layers": [],
        "jobs": [
            {"species": "H", "energy_idx": 0, "energy_gev_per_n": 1.0, "events": 2000},
            {"species": "H", "energy_idx": 1, "energy_gev_per_n": 1.0, "events": 2000},
        ],
        "physics_list": args.physics_list,
        "cut_mm": args.cut_mm,
        "seed": args.seed,
        "incidence": "normal",
        "phantom_thickness_cm": 2.0,
        "xy_half_cm": 200.0,
    }
    out = _run_layer_subprocess(spec)
    r = out["results"][0]
    dedx_mev_cm2_g = r["gy_per_primary_per_m2"] * 1e4 / (MEV_TO_J * 1000.0)
    print(f"Geant4 version: {out['geant4_version']}")
    print(
        f"1 GeV proton in 2 cm G4_WATER: dE/dx_eff={dedx_mev_cm2_g:.3f} MeV*cm^2/g "
        f"(NIST PSTAR electronic ~2.21; nuclear interactions add small tail)"
    )
    print(
        f"Q_eff={r['effective_q']:.3f} | "
        f"primary={r['primary_eq_fraction']*100:.1f}% "
        f"neutron={r['neutron_eq_fraction']*100:.1f}% "
        f"fragment={r['fragment_eq_fraction']*100:.1f}% "
        f"photon={r['photon_eq_fraction']*100:.1f}%"
    )


def _run_msl_check(args: argparse.Namespace) -> None:
    """Order-of-magnitude check vs Zeitlin et al. (2013) MSL RAD cruise measurement."""
    bundle = load_crdb_spectra_bundle(args.spectra, verify_checksum=True)
    # AMS-02 2011/05-2018/05 overlaps MSL cruise (2011-2012, phi ~ 637 MV at 1 AU).
    quads: Dict[str, List[Tuple[float, float, float]]] = {}
    energies_by_sp: Dict[str, List[float]] = {}
    for sp in args.species:
        spec = bundle[sp]["high_energy"]
        e_min = max(0.5, float(spec.energies_gev_per_n().min()))
        quad = build_energy_quadrature(spec, e_min_gev_n=e_min, e_max_gev_n=100.0, n_energies=8)
        quads[sp] = quad
        energies_by_sp[sp] = [q[0] for q in quad]

    layer_spec = {
        "layers": [["G4_Al", float(args.al_shield_g_per_cm2)]],
        "jobs": _make_worker_jobs(energies_by_sp, args.events),
        "physics_list": args.physics_list,
        "cut_mm": args.cut_mm,
        "seed": args.seed,
        "incidence": args.incidence,
        "phantom_thickness_cm": 1.0,
        "xy_half_cm": 200.0,
    }
    t0 = time.time()
    out = _run_layer_subprocess(layer_spec)
    point = _aggregate_point(
        args.al_shield_g_per_cm2, out, {"ams02_1au": quads}, "ams02_1au", args.incidence
    )
    elapsed = time.time() - t0
    mgy_day = point["absorbed_dose_rate_gy_per_year"] * 1000.0 / 365.25
    msv_day = point["dose_rate_sv_per_year"] * 1000.0 / 365.25
    q_eff = msv_day / mgy_day if mgy_day > 0 else 0.0
    report = {
        "geant4_version": out["geant4_version"],
        "physics_list": args.physics_list,
        "shield_al_g_per_cm2": args.al_shield_g_per_cm2,
        "spectrum_source": "AMS-02 1 AU solar-modulated (CRDB, phi ~ 590-640 MV)",
        "incidence": args.incidence,
        "phantom": "1 cm G4_WATER",
        "simulated_mgy_per_day": mgy_day,
        "simulated_msv_per_day": msv_day,
        "simulated_sv_per_year": point["dose_rate_sv_per_year"],
        "simulated_q": q_eff,
        "breakdown_sv_per_year": {
            "primary": point["primary_dose_rate_sv_per_year"],
            "neutron": point["neutron_dose_rate_sv_per_year"],
            "fragment": point["fragment_dose_rate_sv_per_year"],
            "photon": point["photon_dose_rate_sv_per_year"],
        },
        "measured_zeitlin_2013": {
            "mgy_per_day": 0.48,
            "msv_per_day": 1.84,
            "msv_per_day_unc": 0.33,
            "quality_factor": 3.82,
        },
        "ratio_msv_sim_to_measured": msv_day / 1.84,
        "ratio_mgy_sim_to_measured": mgy_day / 0.48,
        "elapsed_s": elapsed,
    }
    args.msl_output.parent.mkdir(parents=True, exist_ok=True)
    args.msl_output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"MSL RAD check ({args.al_shield_g_per_cm2:g} g/cm2 Al, AMS-02 1 AU, {elapsed:.1f}s):\n"
        f"  Simulated: {mgy_day:.3f} mGy/day, {msv_day:.3f} mSv/day (Q={q_eff:.2f})\n"
        f"  Measured (Zeitlin 2013): 0.48 mGy/day, 1.84 +/- 0.33 mSv/day (Q=3.82)\n"
        f"  Ratio (sim/meas): {mgy_day/0.48:.2f}x (Gy), {msv_day/1.84:.2f}x (Sv_eq)\n"
        f"  Saved to {args.msl_output}"
    )


def _run_grid(args: argparse.Namespace) -> None:
    """Run full Geant4 LIS grid across materials, reusing monoenergetic runs per envelope."""
    bundle = load_crdb_spectra_bundle(args.spectra, verify_checksum=True)
    spectrum_sha = sha256_file(args.spectra)

    # All envelopes share the exact same energy quadrature centers!
    quads_by_env: Dict[str, Dict[str, List[Tuple[float, float, float]]]] = {
        env: {} for env in args.envelopes
    }
    energies_by_sp: Dict[str, List[float]] = {}
    for sp in args.species:
        low = bundle[sp]["low_energy"].active_bins()
        high = bundle[sp]["high_energy"].active_bins()
        nom, cons = build_lis_envelope(sp, low, high, high_energy_min_gev_per_n=10.0)
        for env in args.envelopes:
            spec = nom if env == "nominal" else cons
            quad = build_energy_quadrature(
                spec, e_min_gev_n=0.05, e_max_gev_n=100.0, n_energies=args.n_energies
            )
            quads_by_env[env][sp] = quad
            energies_by_sp[sp] = [q[0] for q in quad]

    jobs = _make_worker_jobs(energies_by_sp, args.events)
    materials = [(m.split(":")[0], float(m.split(":")[1])) for m in args.materials]
    grid = sorted(float(x) for x in args.grid)

    # Deduplicate x=0.0 so unshielded run is computed only once.
    tasks = []
    seen_zero = False
    for mat_name, rho in materials:
        for areal_x in grid:
            if areal_x == 0.0 and seen_zero:
                continue
            if areal_x == 0.0:
                seen_zero = True
            xy_half_cm = max(200.0, 3.0 * (areal_x / (rho / 1000.0)))
            layers = [] if areal_x == 0.0 else [[mat_name, areal_x]]
            tasks.append(
                (
                    mat_name,
                    areal_x,
                    {
                        "layers": layers,
                        "jobs": jobs,
                        "physics_list": args.physics_list,
                        "cut_mm": args.cut_mm,
                        "seed": args.seed + int(areal_x * 13) + (len(mat_name) * 101),
                        "incidence": args.incidence,
                        "phantom_thickness_cm": args.phantom_thickness_cm,
                        "xy_half_cm": xy_half_cm,
                    },
                )
            )

    t0 = time.time()
    print(
        f"Running {len(tasks)} Geant4 layer tasks "
        f"({len(jobs)} jobs/layer, {args.events} events/job, workers={args.workers})...",
        flush=True,
    )
    outputs: Dict[Tuple[str, float], dict] = {}
    zero_output: Optional[dict] = None
    geant4_version = ""
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {
            pool.submit(_run_layer_subprocess, spec): (mat_name, areal_x)
            for mat_name, areal_x, spec in tasks
        }
        for fut in as_completed(futs):
            mat_name, areal_x = futs[fut]
            out = fut.result()
            geant4_version = out["geant4_version"]
            if areal_x == 0.0:
                zero_output = out
            else:
                outputs[(mat_name, areal_x)] = out
            print(
                f"  finished {mat_name:22s} x={areal_x:6.1f} g/cm2 ({time.time()-t0:.1f}s)",
                flush=True,
            )

    tables = []
    for mat_name, rho in materials:
        for env in args.envelopes:
            points = []
            for areal_x in grid:
                wout = zero_output if areal_x == 0.0 else outputs[(mat_name, areal_x)]
                pt = _aggregate_point(areal_x, wout, quads_by_env, env, args.incidence)
                points.append(pt)
                q_avg = (
                    pt["dose_rate_sv_per_year"] / pt["absorbed_dose_rate_gy_per_year"]
                    if pt["absorbed_dose_rate_gy_per_year"] > 0
                    else 0.0
                )
                sv_80 = 80.0 * pt["dose_rate_sv_per_year"]
                n_pct = (
                    100.0 * pt["neutron_dose_rate_sv_per_year"] / pt["dose_rate_sv_per_year"]
                    if pt["dose_rate_sv_per_year"] > 0
                    else 0.0
                )
                print(
                    f"  [{mat_name:20s} | {env:12s} | x={areal_x:6.1f}] "
                    f"D={pt['absorbed_dose_rate_gy_per_year']:.3f} Gy/yr  "
                    f"H={pt['dose_rate_sv_per_year']:.3f} Sv/yr (Q={q_avg:.2f}, "
                    f"80yr={sv_80:.2f} Sv, n={n_pct:.1f}%)",
                    flush=True,
                )
            tables.append(
                {
                    "name": f"{mat_name} ({env})",
                    "added_material_density_kg_per_m3": rho,
                    "interpolation": "log_linear",
                    "metadata": {
                        "source_tool": "Geant4 (geant4-pybind==0.1.4)",
                        "tool_version": geant4_version,
                        "physics_list": args.physics_list,
                        "production_cuts": f"{args.cut_mm:g} mm default",
                        "geometry": (
                            f"{args.incidence} incidence slab + "
                            f"{args.phantom_thickness_cm:g} cm G4_WATER phantom"
                        ),
                        "random_seed": int(args.seed),
                        "species": list(args.species),
                        "spectrum_id": args.spectra.name,
                        "spectrum_sha256": spectrum_sha,
                        "material_stack": mat_name,
                        "scoring_quantity": "energy_deposition_with_ICRP60_Q_LET",
                        "dose_quantity_label": "dose equivalent (Sv, ICRP 60 Q(L) proxy)",
                        "is_proxy": True,
                        "conversion_reference": (
                            "Step-level ICRP 60 Q(L_inf) using G4EmCalculator electronic "
                            "dE/dx in water (not organ-weighted ICRP 103 effective dose)."
                        ),
                        "illustrative_only": False,
                        "spectrum_envelope": env,
                        "scenario_label": mat_name,
                        "notes": (
                            f"{args.n_energies} log-spaced bins in [0.05, 100] GeV/n; "
                            f"{args.events} primaries per (species, E, x). "
                            "Log-log interpolation bridges Voyager 1 / AMS-02 gap."
                        ),
                    },
                    "points": points,
                }
            )

    payload = {"tables": tables}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(tables)} Geant4 response tables to {args.output} ({time.time()-t0:.1f}s)")


def main() -> None:
    """Dispatch CLI mode."""
    args = parse_args()
    if args.mode == "worker":
        _run_worker(args.worker_spec, args.worker_out)
    elif args.mode == "selftest":
        _run_selftest(args)
    elif args.mode == "msl-check":
        _run_msl_check(args)
    else:
        _run_grid(args)


if __name__ == "__main__":
    main()
