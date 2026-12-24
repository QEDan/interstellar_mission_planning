"""Simplify imports"""
from .engine import Engine
from .solar_sail import SolarSail
from .swimmer import Swimmer, ISMEnvironment, TripProfile
from .starship import Starship, NumericalIntegrationError
from .radiation import (
    ExposureSegment,
    RadiationAssumptions,
    ShieldMaterial,
    ShieldingResult,
    illustrative_material_models,
    required_shielding_mass,
    required_shielding_mass_vs_target_dose,
)

__all__ = [
    'Engine',
    'SolarSail',
    'Swimmer',
    'ISMEnvironment',
    'TripProfile',
    'Starship',
    'NumericalIntegrationError',
    'ExposureSegment',
    'RadiationAssumptions',
    'ShieldMaterial',
    'ShieldingResult',
    'illustrative_material_models',
    'required_shielding_mass',
    'required_shielding_mass_vs_target_dose',
]
