"""Tests for radiation shielding screening and transport-backed calculations."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

from src.radiation import (
    ActiveShieldingSensitivity,
    CreditedMaterialInventory,
    DEFAULT_DISCOUNTED_REGOLITH_INVENTORY_KG,
    DEFAULT_GROSS_REGOLITH_INVENTORY_KG,
    DEFAULT_WATER_INVENTORY_KG,
    ExposureSegment,
    MaterialAllocation,
    ProtectedZoneGeometry,
    RadiationAssumptions,
    ShieldMaterial,
    evaluate_msl_rad_check,
    illustrative_material_models,
    plot_response_shielding_mass_vs_dose,
    required_shielding_mass,
    required_shielding_mass_vs_target_dose,
    round_to_one_sig_fig,
    solve_added_passive_shield_mass,
    solve_nominal_and_fallback,
)
from src.radiation_data import (
    SECONDS_PER_JULIAN_YEAR,
    CosmicRaySpectrum,
    DoseResponseTable,
    ResponsePoint,
    SpectrumBin,
    TransportMetadata,
    build_lis_envelope,
    load_crdb_spectra_bundle,
    load_response_tables,
)

FIXTURE_DIR = Path(__file__).parent / 'fixtures'


def make_assumptions(**kwargs):
    defaults = {
        'exposure_profile': [
            ExposureSegment(30.0, 0.01),
            ExposureSegment(50.0, 0.02),
        ],
        'log_dose_rate_sigma': 0.0,
    }
    defaults.update(kwargs)
    return RadiationAssumptions(**defaults)


def make_transport_metadata(**kwargs):
    defaults = {
        'source_tool': 'Geant4',
        'tool_version': '11.2.0-test-fixture',
        'physics_list': 'QGSP_BIC_HP',
        'production_cuts': '1 mm default',
        'geometry': 'layered slab + 30 cm G4_WATER phantom',
        'random_seed': 42,
        'species': ('H', 'He'),
        'spectrum_id': 'crdb_h_excerpt.json',
        'spectrum_sha256': 'abc123',
        'material_stack': 'regolith + polyethylene',
        'scoring_quantity': 'energy_deposition',
        'dose_quantity_label': 'dose equivalent proxy (Sv)',
        'is_proxy': True,
        'conversion_reference': 'Test constant Q proxy',
        'illustrative_only': False,
        'spectrum_envelope': 'nominal',
    }
    defaults.update(kwargs)
    return TransportMetadata(**defaults)


def make_nonmonotonic_table(name='test_poly', **meta_kwargs):
    points = (
        ResponsePoint(0.0, 0.08),
        ResponsePoint(3.0, 0.10),   # secondary buildup peak
        ResponsePoint(10.0, 0.05),
        ResponsePoint(30.0, 0.02),
        ResponsePoint(100.0, 0.01),
    )
    return DoseResponseTable(
        name=name,
        added_material_density_kg_per_m3=940.0,
        points=points,
        metadata=make_transport_metadata(**meta_kwargs),
        interpolation='log_linear',
    )


def test_geometry_and_lifetime_dose():
    assumptions = make_assumptions()
    expected_area = 2 * 2 * np.pi * 3200 * (16000 + 3200)
    assert assumptions.full_enclosure_area_m2 == pytest.approx(expected_area)
    assert assumptions.unshielded_lifetime_dose_sv == pytest.approx(1.3)


def test_uncertainty_raises_protection_percentile_dose():
    certain = make_assumptions()
    uncertain = make_assumptions(log_dose_rate_sigma=0.2)
    assert uncertain.unshielded_lifetime_dose_sv > certain.unshielded_lifetime_dose_sv


def test_required_mass_hits_target_and_converts_thickness():
    assumptions = make_assumptions()
    material = ShieldMaterial('test', 1000, 0.05, 0.02, 0.05)
    result = required_shielding_mass(0.5, assumptions, material)

    assert result.required_mass_kg is not None
    assert result.predicted_lifetime_dose_sv == pytest.approx(0.5)
    assert result.required_mass_kg == pytest.approx(
        assumptions.full_enclosure_area_m2 * result.required_areal_density_kg_per_m2
    )
    assert result.required_thickness_m == pytest.approx(
        result.required_areal_density_kg_per_m2 / material.density_kg_per_m3
    )


def test_target_below_secondary_floor_is_infeasible():
    assumptions = make_assumptions()
    material = ShieldMaterial('high floor', 1000, 0.1, 0.2, 0.1)
    result = required_shielding_mass(0.01, assumptions, material)
    assert result.required_mass_kg is None


def test_target_above_unshielded_dose_requires_no_added_mass():
    assumptions = make_assumptions()
    result = required_shielding_mass(
        2.0, assumptions, illustrative_material_models()[0]
    )
    assert result.required_mass_kg == 0.0
    assert result.required_areal_density_kg_per_m2 == 0.0


def test_invalid_profile_and_target_raise():
    with pytest.raises(ValueError, match='sum to the resident lifetime'):
        RadiationAssumptions(
            [ExposureSegment(79.0, 0.01)],
            log_dose_rate_sigma=0.0,
        )
    with pytest.raises(ValueError, match='finite and positive'):
        required_shielding_mass(
            0.0,
            make_assumptions(),
            illustrative_material_models()[0],
        )


def test_mass_vs_dose_plot_returns_results_and_marks_infeasible():
    assumptions = make_assumptions()
    material = ShieldMaterial('test', 1000, 0.05, 0.02, 0.05)
    figure, axes, results = required_shielding_mass_vs_target_dose(
        [0.01, 0.5, 2.0],
        assumptions,
        [material],
    )

    assert list(results) == ['test']
    assert len(results['test']) == 3
    assert results['test'][0].required_mass_kg is None
    assert results['test'][1].required_mass_kg is not None
    assert results['test'][2].required_mass_kg == 0.0
    assert axes.get_xscale() == 'log'
    plt.close(figure)


def test_spectrum_fixture_checksum_and_isotropic_fluence():
    bundle_path = FIXTURE_DIR / 'crdb_h_excerpt.json'
    bundle = load_crdb_spectra_bundle(bundle_path, verify_checksum=True)
    low = bundle['H']['low_energy']
    high = bundle['H']['high_energy']
    nominal, conservative = build_lis_envelope(
        'H', low.active_bins(), high.active_bins(), high_energy_min_gev_per_n=10.0
    )

    assert len(low.active_bins()) == 3
    assert len(high.active_bins()) == 2
    assert 'gap' in nominal.notes.lower()
    assert np.all(conservative.fluxes() >= nominal.fluxes())

    fluence = low.to_isotropic_fluence(80.0)
    expected_factor = 4.0 * np.pi * 80.0 * SECONDS_PER_JULIAN_YEAR
    assert fluence.differential_fluence == pytest.approx(low.fluxes() * expected_factor)


def test_spectrum_checksum_mismatch_and_invalid_units_fail(tmp_path):
    tampered = tmp_path / 'crdb_h_excerpt.json'
    tampered.write_text((FIXTURE_DIR / 'crdb_h_excerpt.json').read_text(encoding='utf-8') + ' ',
                        encoding='utf-8')
    with pytest.raises(ValueError, match='Checksum mismatch'):
        load_crdb_spectra_bundle(
            tampered, metadata_path=FIXTURE_DIR / 'metadata.json', verify_checksum=True
        )

    with pytest.raises(ValueError, match='Invalid energy bin ordering'):
        SpectrumBin(e_mean=1.0, e_low=2.0, e_high=1.0, flux=10.0)

    with pytest.raises(ValueError, match='Unsupported energy_type'):
        CosmicRaySpectrum(
            species='H',
            bins=(SpectrumBin(1.0, 0.9, 1.1, 10.0),),
            energy_type='R',
        )


def test_protected_zone_geometry_and_credited_inventory():
    full = ProtectedZoneGeometry(area_fraction=1.0)
    ten_pct = ProtectedZoneGeometry(area_fraction=0.10)
    assert full.areal_density_g_per_cm2(DEFAULT_WATER_INVENTORY_KG) == pytest.approx(
        0.003498, rel=1e-2
    )
    assert full.areal_density_g_per_cm2(DEFAULT_DISCOUNTED_REGOLITH_INVENTORY_KG) == pytest.approx(
        1.658, rel=1e-2
    )
    assert full.areal_density_g_per_cm2(DEFAULT_GROSS_REGOLITH_INVENTORY_KG) == pytest.approx(
        16.58, rel=1e-2
    )
    assert ten_pct.areal_density_g_per_cm2(
        DEFAULT_DISCOUNTED_REGOLITH_INVENTORY_KG
    ) == pytest.approx(
        10.0 * full.areal_density_g_per_cm2(DEFAULT_DISCOUNTED_REGOLITH_INVENTORY_KG)
    )
    assert ten_pct.mass_kg_for_areal_density(25.0) == pytest.approx(
        ten_pct.protected_area_m2 * 25.0 * 10.0
    )

    with pytest.raises(ValueError, match='Double-counting|over-allocation'):
        MaterialAllocation('regolith', available_mass_kg=100.0, credited_mass_kg=101.0)
    with pytest.raises(ValueError, match='Duplicate material names'):
        CreditedMaterialInventory((
            MaterialAllocation('regolith', 100.0, 50.0),
            MaterialAllocation('Regolith', 100.0, 50.0),
        ))


def test_nonmonotonic_response_interpolation_and_solver():
    table = make_nonmonotonic_table()
    assert not table.is_monotone_nonincreasing()
    assert table.dose_rate_sv_per_year(3.0) == pytest.approx(0.10)
    with pytest.raises(ValueError, match='refusing to extrapolate'):
        table.dose_rate_sv_per_year(150.0)

    geom = ProtectedZoneGeometry(area_fraction=0.10)
    # 80 yr * 0.05 Sv/yr = 4 Sv at 10 g/cm^2; 80 yr * 0.02 = 1.6 Sv at 30 g/cm^2;
    # 80 yr * 0.01 = 0.8 Sv at 100 g/cm^2.
    # Credited baseline = 10 g/cm^2 (placed in stack, not subtracted from dose).
    baseline_mass = geom.mass_kg_for_areal_density(10.0)
    inventory = CreditedMaterialInventory((
        MaterialAllocation('regolith', available_mass_kg=baseline_mass,
                           credited_mass_kg=baseline_mass),
    ))
    pair = solve_nominal_and_fallback(table, geom, inventory, lifetime_years=80.0)
    assert pair['nominal'].target_dose_sv == 1.0
    assert pair['fallback'].target_dose_sv == 2.0
    assert pair['nominal'].required_added_areal_density_g_per_cm2 is not None
    assert pair['fallback'].required_added_areal_density_g_per_cm2 is not None
    assert pair['nominal'].predicted_lifetime_dose_sv == pytest.approx(1.0)
    assert pair['fallback'].predicted_lifetime_dose_sv == pytest.approx(2.0)
    assert (pair['nominal'].required_added_mass_kg
            > pair['fallback'].required_added_mass_kg)
    assert pair['nominal'].rounded_added_mass_kg == round_to_one_sig_fig(
        pair['nominal'].required_added_mass_kg
    )

    infeasible = solve_added_passive_shield_mass(0.5, table, geom, inventory, lifetime_years=80.0)
    assert infeasible.required_added_mass_kg is None
    assert infeasible.rounded_added_mass_kg is None


def test_illustrative_table_rejected_and_active_shielding_separated(tmp_path):
    geom = ProtectedZoneGeometry(area_fraction=0.10)
    illustrative_table = make_nonmonotonic_table(illustrative_only=True)
    with pytest.raises(ValueError, match='illustrative'):
        solve_added_passive_shield_mass(1.0, illustrative_table, geom)
    with pytest.raises(ValueError, match='illustrative_only'):
        plot_response_shielding_mass_vs_dose([1.0, 2.0], [illustrative_table], geom)

    payload = {
        'tables': [{
            'name': 'bad_illustrative',
            'added_material_density_kg_per_m3': 940.0,
            'metadata': {
                **make_transport_metadata(illustrative_only=True).__dict__,
                'species': ['H', 'He'],
            },
            'points': [
                {'areal_density_g_per_cm2': 0.0, 'dose_rate_sv_per_year': 0.1},
                {'areal_density_g_per_cm2': 10.0, 'dose_rate_sv_per_year': 0.05},
            ],
        }]
    }
    json_path = tmp_path / 'bad.json'
    json_path.write_text(json.dumps(payload), encoding='utf-8')
    with pytest.raises(ValueError, match='illustrative_only'):
        load_response_tables(json_path, require_non_illustrative=True)

    with pytest.raises(ValueError, match='separately'):
        ActiveShieldingSensitivity(
            label='optimistic magnet',
            justification_note='test',
            active_system_mass_included_in_passive=True,
        )


def test_msl_rad_check_and_transport_plot():
    # 0.672 Sv/yr == 1.84 mSv/day
    ok = evaluate_msl_rad_check(0.672)
    assert ok.within_order_of_magnitude
    assert ok.ratio_sim_to_measured == pytest.approx(1.0, rel=1e-2)

    bad = evaluate_msl_rad_check(5.0)
    assert not bad.within_order_of_magnitude

    geom = ProtectedZoneGeometry(area_fraction=0.10)
    nom_table = make_nonmonotonic_table(name='poly_nom', spectrum_envelope='nominal')
    cons_table = make_nonmonotonic_table(name='poly_cons', spectrum_envelope='conservative')
    fig, axes, results = plot_response_shielding_mass_vs_dose(
        [0.5, 1.0, 2.0, 4.0],
        [nom_table, cons_table],
        geom,
        lifetime_years=80.0,
    )
    assert set(results) == {'poly_nom', 'poly_cons'}
    assert results['poly_nom'][0].required_added_mass_kg is None
    assert axes.get_ylabel() == 'Added passive shield mass (kg)'
    assert '80-year' in axes.get_xlabel()
    plt.close(fig)
