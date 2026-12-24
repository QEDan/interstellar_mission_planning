"""Tests for the radiation shielding screening calculations."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from src.radiation import (
    ExposureSegment,
    RadiationAssumptions,
    ShieldMaterial,
    illustrative_material_models,
    required_shielding_mass,
    required_shielding_mass_vs_target_dose,
)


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
