// Minimal, reproducible Geant4 slab/phantom cosmic-ray shielding model.
//
// Geometry: World (G4_Galactic) -> optional baseline shield slab (regolith/water)
//           -> optional added passive shield slab (e.g., polyethylene/water)
//           -> ICRU-like water tissue phantom slab (G4_WATER, 30 cm thick).
//
// Physics list: Configurable via --physics-list (default QGSP_BIC_HP, recommended
// for GeV/nucleon cosmic rays and secondary neutron transport).
//
// Outputs a single JSON point record (energy deposition in Gy per unit fluence,
// plus species-resolved secondary deposition breakdown) suitable for merging
// into a DoseResponseTable by radiation_transport/run_grid.py.
//
// Note: This program does NOT fabricate results. It must be compiled and run
// against a real Geant4 installation.

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "G4Box.hh"
#include "G4IonTable.hh"
#include "G4LogicalVolume.hh"
#include "G4Material.hh"
#include "G4NistManager.hh"
#include "G4PVPlacement.hh"
#include "G4ParticleGun.hh"
#include "G4ParticleTable.hh"
#include "G4PhysListFactory.hh"
#include "G4RunManagerFactory.hh"
#include "G4Step.hh"
#include "G4SystemOfUnits.hh"
#include "G4Track.hh"
#include "G4UserEventAction.hh"
#include "G4UserRunAction.hh"
#include "G4UserSteppingAction.hh"
#include "G4VUserActionInitialization.hh"
#include "G4VUserDetectorConstruction.hh"
#include "G4VUserPrimaryGeneratorAction.hh"
#include "G4Version.hh"
#include "Randomize.hh"

namespace {

struct SimConfig {
    std::string species = "proton";
    double energy_gev_per_n = 1.0;
    std::string baseline_material = "none";
    double baseline_g_per_cm2 = 0.0;
    std::string added_material = "G4_POLYETHYLENE";
    double added_g_per_cm2 = 10.0;
    std::string physics_list = "QGSP_BIC_HP";
    double cut_mm = 1.0;
    long n_events = 10000;
    long seed = 42;
    std::string output_json = "";
    double phantom_thickness_cm = 30.0;
    double slab_half_xy_cm = 50.0;
};

struct ScoreAccumulator {
    double total_edep_mev = 0.0;
    double total_edep_sq_mev2 = 0.0;
    double neutron_edep_mev = 0.0;
    double photon_edep_mev = 0.0;
    double primary_edep_mev = 0.0;
    double fragment_edep_mev = 0.0;
    double phantom_mass_kg = 0.0;
    long n_events = 0;

    void Reset(long events, double mass_kg) {
        total_edep_mev = 0.0;
        total_edep_sq_mev2 = 0.0;
        neutron_edep_mev = 0.0;
        photon_edep_mev = 0.0;
        primary_edep_mev = 0.0;
        fragment_edep_mev = 0.0;
        phantom_mass_kg = mass_kg;
        n_events = events;
    }
};

G4Material* BuildMaterial(const std::string& name) {
    auto* nist = G4NistManager::Instance();
    if (name == "LUNAR_REGOLITH_PROXY") {
        // Simplified oxide regolith mixture (~SiO2/Al2O3/FeO/CaO/MgO) at 1.8 g/cm^3.
        if (auto* existing = G4Material::GetMaterial(name, false)) {
            return existing;
        }
        auto* reg = new G4Material(name, 1.8 * g / cm3, 5);
        reg->AddMaterial(nist->FindOrBuildMaterial("G4_SILICON_DIOXIDE"), 0.45);
        reg->AddMaterial(nist->FindOrBuildMaterial("G4_ALUMINUM_OXIDE"), 0.15);
        reg->AddMaterial(nist->FindOrBuildMaterial("G4_FERROUS_OXIDE"), 0.15);
        reg->AddMaterial(nist->FindOrBuildMaterial("G4_CALCIUM_OXIDE"), 0.15);
        reg->AddMaterial(nist->FindOrBuildMaterial("G4_MAGNESIUM_OXIDE"), 0.10);
        return reg;
    }
    auto* mat = nist->FindOrBuildMaterial(name);
    if (!mat) {
        throw std::runtime_error("Unknown Geant4 material: " + name);
    }
    return mat;
}

class SlabDetectorConstruction : public G4VUserDetectorConstruction {
public:
    explicit SlabDetectorConstruction(const SimConfig& cfg) : cfg_(cfg) {}

    G4VPhysicalVolume* Construct() override {
        auto* world_mat = BuildMaterial("G4_Galactic");
        auto* phantom_mat = BuildMaterial("G4_WATER");

        const double xy_half = cfg_.slab_half_xy_cm * cm;
        double base_thick = 0.0;
        G4Material* base_mat = nullptr;
        if (cfg_.baseline_g_per_cm2 > 0.0 && cfg_.baseline_material != "none") {
            base_mat = BuildMaterial(cfg_.baseline_material);
            const double rho_g_cm3 = base_mat->GetDensity() / (g / cm3);
            base_thick = (cfg_.baseline_g_per_cm2 / rho_g_cm3) * cm;
        }

        double add_thick = 0.0;
        G4Material* add_mat = nullptr;
        if (cfg_.added_g_per_cm2 > 0.0 && cfg_.added_material != "none") {
            add_mat = BuildMaterial(cfg_.added_material);
            const double rho_g_cm3 = add_mat->GetDensity() / (g / cm3);
            add_thick = (cfg_.added_g_per_cm2 / rho_g_cm3) * cm;
        }

        const double phantom_thick = cfg_.phantom_thickness_cm * cm;
        const double total_z = base_thick + add_thick + phantom_thick;
        const double world_z_half = 0.5 * total_z + 100.0 * cm;

        auto* world_box = new G4Box("World", xy_half + 50.0 * cm, xy_half + 50.0 * cm, world_z_half);
        auto* world_lv = new G4LogicalVolume(world_box, world_mat, "World");
        auto* world_pv = new G4PVPlacement(nullptr, {}, world_lv, "World", nullptr, false, 0);

        double z_cursor = -0.5 * total_z;
        if (base_mat && base_thick > 0.0) {
            auto* box = new G4Box("BaselineShield", xy_half, xy_half, 0.5 * base_thick);
            auto* lv = new G4LogicalVolume(box, base_mat, "BaselineShield");
            new G4PVPlacement(nullptr, {0, 0, z_cursor + 0.5 * base_thick}, lv,
                              "BaselineShield", world_lv, false, 0);
            z_cursor += base_thick;
        }
        if (add_mat && add_thick > 0.0) {
            auto* box = new G4Box("AddedShield", xy_half, xy_half, 0.5 * add_thick);
            auto* lv = new G4LogicalVolume(box, add_mat, "AddedShield");
            new G4PVPlacement(nullptr, {0, 0, z_cursor + 0.5 * add_thick}, lv,
                              "AddedShield", world_lv, false, 0);
            z_cursor += add_thick;
        }

        auto* phantom_box = new G4Box("Phantom", xy_half, xy_half, 0.5 * phantom_thick);
        phantom_lv_ = new G4LogicalVolume(phantom_box, phantom_mat, "Phantom");
        new G4PVPlacement(nullptr, {0, 0, z_cursor + 0.5 * phantom_thick}, phantom_lv_,
                          "Phantom", world_lv, false, 0);

        const double vol_cm3 = (2.0 * xy_half / cm) * (2.0 * xy_half / cm) * (phantom_thick / cm);
        phantom_mass_kg_ = (vol_cm3 * (phantom_mat->GetDensity() / (g / cm3))) / 1000.0;
        return world_pv;
    }

    G4LogicalVolume* PhantomLV() const { return phantom_lv_; }
    double PhantomMassKg() const { return phantom_mass_kg_; }
    double StartZ() const {
        double base_thick = 0.0;
        if (cfg_.baseline_g_per_cm2 > 0.0 && cfg_.baseline_material != "none") {
            auto* mat = BuildMaterial(cfg_.baseline_material);
            base_thick = (cfg_.baseline_g_per_cm2 / (mat->GetDensity() / (g / cm3))) * cm;
        }
        double add_thick = 0.0;
        if (cfg_.added_g_per_cm2 > 0.0 && cfg_.added_material != "none") {
            auto* mat = BuildMaterial(cfg_.added_material);
            add_thick = (cfg_.added_g_per_cm2 / (mat->GetDensity() / (g / cm3))) * cm;
        }
        return -0.5 * (base_thick + add_thick + cfg_.phantom_thickness_cm * cm) - 20.0 * cm;
    }

private:
    const SimConfig& cfg_;
    G4LogicalVolume* phantom_lv_ = nullptr;
    double phantom_mass_kg_ = 1.0;
};

class SlabPrimaryGenerator : public G4VUserPrimaryGeneratorAction {
public:
    SlabPrimaryGenerator(const SimConfig& cfg, double start_z) : cfg_(cfg), start_z_(start_z) {
        gun_ = new G4ParticleGun(1);
    }
    ~SlabPrimaryGenerator() override { delete gun_; }

    void GeneratePrimaries(G4Event* event) override {
        auto* ptable = G4ParticleTable::GetParticleTable();
        G4ParticleDefinition* particle = nullptr;
        int nucleons = 1;
        if (cfg_.species == "proton" || cfg_.species == "H") {
            particle = ptable->FindParticle("proton");
            nucleons = 1;
        } else if (cfg_.species == "alpha" || cfg_.species == "He") {
            particle = ptable->FindParticle("alpha");
            nucleons = 4;
        } else if (cfg_.species == "C" || cfg_.species == "C12") {
            particle = G4IonTable::GetIonTable()->GetIon(6, 12, 0.0);
            nucleons = 12;
        } else if (cfg_.species == "O" || cfg_.species == "O16") {
            particle = G4IonTable::GetIonTable()->GetIon(8, 16, 0.0);
            nucleons = 16;
        } else if (cfg_.species == "Fe" || cfg_.species == "Fe56") {
            particle = G4IonTable::GetIonTable()->GetIon(26, 56, 0.0);
            nucleons = 56;
        } else {
            throw std::runtime_error("Unsupported species: " + cfg_.species);
        }

        gun_->SetParticleDefinition(particle);
        gun_->SetParticleEnergy(cfg_.energy_gev_per_n * nucleons * GeV);

        // Isotropic cosine-weighted incidence across the front face (+z hemisphere).
        const double u = G4UniformRand();
        const double cos_theta = std::sqrt(u);
        const double sin_theta = std::sqrt(1.0 - u);
        const double phi = 2.0 * M_PI * G4UniformRand();
        gun_->SetParticleMomentumDirection({sin_theta * std::cos(phi),
                                            sin_theta * std::sin(phi),
                                            cos_theta});
        gun_->SetParticlePosition({0.0, 0.0, start_z_});
        gun_->GeneratePrimaryVertex(event);
    }

private:
    const SimConfig& cfg_;
    double start_z_;
    G4ParticleGun* gun_;
};

class SlabEventAction : public G4UserEventAction {
public:
    explicit SlabEventAction(ScoreAccumulator& acc) : acc_(acc) {}
    void BeginOfEventAction(const G4Event*) override { event_edep_mev_ = 0.0; }
    void EndOfEventAction(const G4Event*) override {
        acc_.total_edep_mev += event_edep_mev_;
        acc_.total_edep_sq_mev2 += event_edep_mev_ * event_edep_mev_;
    }
    void AddEdep(double edep_mev) { event_edep_mev_ += edep_mev; }
private:
    ScoreAccumulator& acc_;
    double event_edep_mev_ = 0.0;
};

class SlabSteppingAction : public G4UserSteppingAction {
public:
    SlabSteppingAction(G4LogicalVolume* phantom_lv, ScoreAccumulator& acc, SlabEventAction* ev)
        : phantom_lv_(phantom_lv), acc_(acc), ev_(ev) {}

    void UserSteppingAction(const G4Step* step) override {
        auto* lv = step->GetPreStepPoint()->GetTouchableHandle()->GetVolume()->GetLogicalVolume();
        if (lv != phantom_lv_) {
            return;
        }
        const double edep = step->GetTotalEnergyDeposit() / MeV;
        if (edep <= 0.0) {
            return;
        }
        ev_->AddEdep(edep);
        const auto* track = step->GetTrack();
        const int pdg = track->GetDefinition()->GetPDGEncoding();
        if (track->GetTrackID() == 1) {
            acc_.primary_edep_mev += edep;
        } else if (pdg == 2112) {
            acc_.neutron_edep_mev += edep;
        } else if (pdg == 22 || std::abs(pdg) == 11) {
            acc_.photon_edep_mev += edep;
        } else {
            acc_.fragment_edep_mev += edep;
        }
    }

private:
    G4LogicalVolume* phantom_lv_;
    ScoreAccumulator& acc_;
    SlabEventAction* ev_;
};

class SlabActionInit : public G4VUserActionInitialization {
public:
    SlabActionInit(const SimConfig& cfg, const SlabDetectorConstruction* det, ScoreAccumulator& acc)
        : cfg_(cfg), det_(det), acc_(acc) {}

    void Build() const override {
        SetUserAction(new SlabPrimaryGenerator(cfg_, det_->StartZ()));
        auto* ev = new SlabEventAction(acc_);
        SetUserAction(ev);
        SetUserAction(new SlabSteppingAction(det_->PhantomLV(), acc_, ev));
    }

private:
    const SimConfig& cfg_;
    const SlabDetectorConstruction* det_;
    ScoreAccumulator& acc_;
};

SimConfig ParseArgs(int argc, char** argv) {
    SimConfig cfg;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                throw std::runtime_error("Missing value for argument: " + arg);
            }
            return argv[++i];
        };
        if (arg == "--species") cfg.species = next();
        else if (arg == "--energy-gev-per-n") cfg.energy_gev_per_n = std::stod(next());
        else if (arg == "--baseline-material") cfg.baseline_material = next();
        else if (arg == "--baseline-g-per-cm2") cfg.baseline_g_per_cm2 = std::stod(next());
        else if (arg == "--added-material") cfg.added_material = next();
        else if (arg == "--added-g-per-cm2") cfg.added_g_per_cm2 = std::stod(next());
        else if (arg == "--physics-list") cfg.physics_list = next();
        else if (arg == "--cut-mm") cfg.cut_mm = std::stod(next());
        else if (arg == "--events") cfg.n_events = std::stol(next());
        else if (arg == "--seed") cfg.seed = std::stol(next());
        else if (arg == "--output") cfg.output_json = next();
        else throw std::runtime_error("Unknown argument: " + arg);
    }
    return cfg;
}

}  // namespace

int main(int argc, char** argv) {
    const SimConfig cfg = ParseArgs(argc, argv);
    CLHEP::HepRandom::setTheSeed(cfg.seed);

    auto* run_manager = G4RunManagerFactory::CreateRunManager(G4RunManagerType::Serial);
    auto* det = new SlabDetectorConstruction(cfg);
    run_manager->SetUserInitialization(det);

    G4PhysListFactory factory;
    auto* physics = factory.GetReferencePhysList(cfg.physics_list);
    if (!physics) {
        throw std::runtime_error("Geant4 physics list not found: " + cfg.physics_list);
    }
    physics->SetDefaultCutValue(cfg.cut_mm * mm);
    run_manager->SetUserInitialization(physics);

    ScoreAccumulator acc;
    run_manager->SetUserInitialization(new SlabActionInit(cfg, det, acc));
    run_manager->Initialize();
    acc.Reset(cfg.n_events, det->PhantomMassKg());
    run_manager->BeamOn(static_cast<G4int>(cfg.n_events));

    constexpr double kMevToJ = 1.602176634e-13;
    const double area_m2 = std::pow(2.0 * cfg.slab_half_xy_cm / 100.0, 2);
    const double gy_per_primary_per_m2 =
        (acc.total_edep_mev * kMevToJ / acc.phantom_mass_kg) * (area_m2 / cfg.n_events);
    const double total_areal = cfg.baseline_g_per_cm2 + cfg.added_g_per_cm2;

    std::ostringstream out;
    out << std::setprecision(8)
        << "{\n"
        << "  \"geant4_version\": \"" << G4Version << "\",\n"
        << "  \"physics_list\": \"" << cfg.physics_list << "\",\n"
        << "  \"cut_mm\": " << cfg.cut_mm << ",\n"
        << "  \"seed\": " << cfg.seed << ",\n"
        << "  \"species\": \"" << cfg.species << "\",\n"
        << "  \"energy_gev_per_n\": " << cfg.energy_gev_per_n << ",\n"
        << "  \"baseline_material\": \"" << cfg.baseline_material << "\",\n"
        << "  \"baseline_g_per_cm2\": " << cfg.baseline_g_per_cm2 << ",\n"
        << "  \"added_material\": \"" << cfg.added_material << "\",\n"
        << "  \"added_g_per_cm2\": " << cfg.added_g_per_cm2 << ",\n"
        << "  \"total_areal_density_g_per_cm2\": " << total_areal << ",\n"
        << "  \"events\": " << cfg.n_events << ",\n"
        << "  \"absorbed_dose_gy_per_primary_per_m2\": " << gy_per_primary_per_m2 << ",\n"
        << "  \"primary_edep_fraction\": "
        << (acc.total_edep_mev > 0 ? acc.primary_edep_mev / acc.total_edep_mev : 0.0) << ",\n"
        << "  \"neutron_edep_fraction\": "
        << (acc.total_edep_mev > 0 ? acc.neutron_edep_mev / acc.total_edep_mev : 0.0) << ",\n"
        << "  \"fragment_edep_fraction\": "
        << (acc.total_edep_mev > 0 ? acc.fragment_edep_mev / acc.total_edep_mev : 0.0) << ",\n"
        << "  \"photon_edep_fraction\": "
        << (acc.total_edep_mev > 0 ? acc.photon_edep_mev / acc.total_edep_mev : 0.0) << "\n"
        << "}\n";

    if (!cfg.output_json.empty()) {
        std::ofstream file(cfg.output_json);
        file << out.str();
    } else {
        std::cout << out.str();
    }

    delete run_manager;
    return 0;
}
