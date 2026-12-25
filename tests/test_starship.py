"""Tests for Starship class"""
import matplotlib.pyplot as plt
import numpy as np
import pytest
from scimath.units.length import kilometers as km, astronomical_unit
from scimath.units.length import light_year as ly
from scimath.units.length import meters as m
from scimath.units.mass import kilograms as kg
from scimath.units.power import watt
from scimath.units.time import seconds as s, years


from src import SolarSail, Engine, Starship, Swimmer, NumericalIntegrationError
from src.constants import c, g, year, solar_mass


class TestStarship:
    """Tests for the Starship class"""
    def setup_method(self):
        self.fuel_mass = 1.0e10 * kg
        self.engine = Engine(self.fuel_mass)
        self.payload_mass = 50.0 * kg
        self.starship = Starship(self.payload_mass, {'main': self.engine})

    def test_init(self):
        """Test starship initialization"""
        assert isinstance(self.starship, Starship)

    def test_log_entry(self):
        """Test that we can log entries"""
        self.starship.log_entry('test1')
        self.starship.log_entry('test2')
        assert len(self.starship.log_messages) == 3
        assert len(self.starship.history) == 3
        assert self.starship.log_messages[1] == 'test1'
        assert isinstance(self.starship.history[0], dict)

    def test_total_mass(self):
        """Test total mass is correct"""
        mass = self.starship.total_mass()
        assert isinstance(mass / kg, float)
        assert mass == self.starship.payload_mass + self.fuel_mass

    def test_fuel_mass(self):
        """Test fuel mass is correct"""
        mass = self.starship.fuel_mass()
        assert isinstance(mass / kg, float)
        assert mass == self.fuel_mass

    @pytest.mark.parametrize('generate_electricity', [True, False])
    def test_generate_electricity(self, generate_electricity):
        delta_t = 1 * years
        total_energy = self.starship.electrical_power * delta_t
        initial_payload_mass = self.starship.payload_mass
        initial_fuel_mass = self.starship.fuel_mass()
        self.starship.generate_electricity(total_energy)
        total_mass_lost = (initial_fuel_mass + initial_payload_mass) - \
                          (self.starship.payload_mass + self.starship.fuel_mass())
        assert self.starship.payload_mass / kg == initial_payload_mass / kg
        assert self.starship.fuel_mass() / kg < initial_fuel_mass / kg
        assert total_mass_lost / kg > 0.0


    def test_generate_electricity_multi_engine_equal(self):
        """Test exact fuel accounting with multiple equal engines."""
        e1 = Engine(5.0e9 * kg)
        e2 = Engine(5.0e9 * kg)
        ship = Starship(50.0 * kg, {'e1': e1, 'e2': e2})

        initial_fuel_total = ship.fuel_mass()
        energy = ship.electrical_power * (1 * years)
        ship.generate_electricity(energy)

        fuel_drawn_e1 = 5.0e9 * kg - e1.fuel_mass
        fuel_drawn_e2 = 5.0e9 * kg - e2.fuel_mass

        assert abs((fuel_drawn_e1 - fuel_drawn_e2) / kg) < 1e-6
        assert abs(((initial_fuel_total - ship.fuel_mass()) - (fuel_drawn_e1 + fuel_drawn_e2)) / kg) < 1e-6

    def test_generate_electricity_multi_engine_unequal(self):
        """Test fuel distribution across engines with unequal fuel amounts."""
        e1 = Engine(1.0e9 * kg)
        e2 = Engine(9.0e9 * kg)
        ship = Starship(50.0 * kg, {'e1': e1, 'e2': e2})

        initial_fuel_total = ship.fuel_mass()
        energy = ship.electrical_power * (1 * years)
        ship.generate_electricity(energy)

        fuel_drawn_e1 = 1.0e9 * kg - e1.fuel_mass
        fuel_drawn_e2 = 9.0e9 * kg - e2.fuel_mass

        # e2 had 9x fuel of e1, so fuel drawn from e2 should be 9x fuel drawn from e1
        assert abs((fuel_drawn_e2 / fuel_drawn_e1) - 9.0) < 1e-5
        total_drawn = initial_fuel_total - ship.fuel_mass()
        assert abs((total_drawn - (fuel_drawn_e1 + fuel_drawn_e2)) / kg) < 1e-6

    def test_generate_electricity_one_engine_dry(self):
        """Test fuel distribution when one engine is completely dry."""
        e1 = Engine(0.0 * kg)
        e2 = Engine(1.0e10 * kg)
        ship = Starship(50.0 * kg, {'e1': e1, 'e2': e2})

        energy = ship.electrical_power * (1 * years)
        ship.generate_electricity(energy)

        assert e1.fuel_mass == 0.0 * kg
        assert e2.fuel_mass / kg < 1.0e10


    @pytest.mark.parametrize('fuel_fraction', [0.1, 0.5, 0.9])
    @pytest.mark.parametrize('direction', [1, -1])
    def test_accelerate_fuel_mass(self, fuel_fraction, direction):
        """Test accelerate using specific fuel mass values"""
        velocity = self.starship.accelerate(
            fuel_mass=fuel_fraction * self.fuel_mass,
            direction=direction)
        assert isinstance(velocity / (m / s), float)
        assert abs(velocity / c) < 0.5
        assert abs(self.starship.fuel_mass() -
                   (1 - fuel_fraction) * self.fuel_mass) / self.fuel_mass < 0.01
        assert self.starship.time / s > 0
        if direction == 1:
            assert self.starship.position / m > 0
        else:
            assert self.starship.position / m < 0

    @pytest.mark.parametrize('target_velocity', [0.001 * c, 0.01 * c, 0.02 * c])
    @pytest.mark.parametrize('direction', [1, -1])
    def test_accelerate_velocity(self, target_velocity, direction):
        """Test accelerate using specific target velocities"""
        velocity = self.starship.accelerate(
            target_velocity=direction * target_velocity,
            direction=direction)
        assert isinstance(velocity / (m / s), float)
        assert abs(velocity - direction * target_velocity) / target_velocity < 1.0e-3
        assert self.starship.fuel_mass() / kg < self.fuel_mass / kg
        assert self.starship.time / s > 0
        if direction == 1:
            assert self.starship.position / m > 0
        else:
            assert self.starship.position / m < 0

    @pytest.mark.parametrize('fuel_fraction', [0.1, 0.5, 0.9])
    @pytest.mark.parametrize('direction', [1, -1])
    def test_decelerate_fuel_mass(self, fuel_fraction, direction):
        """Test deceleration using specific fuel masses"""
        initial_velocity = 0.1 * c
        self.starship.velocity = initial_velocity
        velocity = self.starship.accelerate(fuel_mass=fuel_fraction * self.fuel_mass,
                                            direction=direction)
        assert isinstance(velocity / (m / s), float)
        if direction == 1:
            assert velocity / c > initial_velocity / c
        else:
            assert velocity / c < initial_velocity / c
        assert abs(self.starship.fuel_mass() -
                   (1 - fuel_fraction) * self.fuel_mass) / self.fuel_mass < 0.01
        assert self.starship.time / s > 0

    @pytest.mark.parametrize('include_gravity', [True, False])
    def test_fuel_mass_retrograde_burn_applies_delta_v_vectorially(self, include_gravity):
        """A fuel-limited reverse burn subtracts rocket Δv; leftover speed is not sign-flipped."""
        initial_velocity = 500.0 * km / s
        acceleration = 1.0e-4 * g
        fuel_to_burn = 0.2 * self.fuel_mass
        self.starship.velocity = initial_velocity

        dry_mass = self.starship.total_mass() - self.starship.engines['main'].fuel_mass
        expected_engine = Engine(
            self.fuel_mass,
            exhaust_velocity=self.starship.engines['main'].exhaust_velocity)
        expected_delta_v = expected_engine.burn_fuel(fuel_to_burn, dry_mass)

        t0 = self.starship.time
        velocity = self.starship.accelerate(
            fuel_mass=fuel_to_burn,
            direction=-1,
            acceleration=acceleration,
            generate_electricity=False,
            include_gravity=include_gravity)

        expected_velocity = initial_velocity - expected_delta_v
        assert abs((velocity - expected_velocity) / (m / s)) < 1.0e-6
        assert velocity / (m / s) > 0.0
        dt = self.starship.time - t0
        assert abs((dt - expected_delta_v / acceleration) / s) < 1.0e-6
        apparent_accel = abs((velocity - initial_velocity) / dt)
        assert abs((apparent_accel - acceleration) / (m / s ** 2)) < 1.0e-9
        remaining_fraction = self.starship.fuel_mass() / self.fuel_mass
        assert abs(remaining_fraction - 0.8) < 1.0e-9

    @pytest.mark.parametrize('target_delta_velocity',
                             [0.001 * c,
                              0.01 * c,
                              0.02 * c])
    @pytest.mark.parametrize('direction', [1, -1])
    def test_decelerate_velocity(self, target_delta_velocity, direction):
        """Test decelerate using specific target velocities"""
        self.starship.engines['main'].fuel_mass = self.fuel_mass
        initial_velocity = 0.03 * c
        target_velocity = initial_velocity + direction * target_delta_velocity
        self.starship.velocity = initial_velocity
        velocity = self.starship.accelerate(target_velocity=target_velocity,
                                            direction=direction)
        assert isinstance(velocity / (m / s), float)
        assert abs(velocity - target_velocity) / target_velocity < 1.0e-3
        assert self.starship.fuel_mass() / kg < self.fuel_mass / kg
        assert self.starship.time / s > 0
        assert self.starship.position / m > 0

    def test_not_enough_fuel(self):
        """Test that we get an exception when insufficient fuel"""
        self.starship.engines['main'].fuel_mass = 1.0e3 * kg
        with pytest.raises(ValueError):
            _ = self.starship.accelerate(target_velocity=0.1 * c)

    @pytest.mark.parametrize('direction', [1, -1])
    def test_cruise(self, direction):
        """Test cruising"""
        distance = 1000 * astronomical_unit
        self.starship.velocity = direction * 0.1 * c
        self.starship.cruise(distance)
        assert abs(direction * self.starship.position - distance) / distance < 1.0e-3
        assert abs(direction * self.starship.velocity /
                   (distance / self.starship.time) - 1) < 1.0e-3
        assert len(self.starship.history) == 2

    @pytest.mark.parametrize('direction', [1, -1])
    def test_wait(self, direction):
        """Test waiting"""
        time = 1.0e3 * s
        self.starship.velocity = direction * 0.1 * c
        self.starship.wait(time)
        assert self.starship.time == time
        assert abs(self.starship.position / m - self.starship.velocity * time / m) < 1.0e-3
        assert len(self.starship.history) == 2

    def test_parse_logs(self):
        """Test parsing of ship logs"""
        time = 1.0e3 * s
        n_logs = 10
        self.starship.velocity = 0.1 * c
        for _ in range(n_logs - 1):
            self.starship.wait(time)
        positions, velocities, fuels, times = self.starship.parse_logs()
        for l in [positions, velocities, fuels, times]:
            assert len(l) == n_logs
        for i in range(n_logs):
            # Units are assumed for parse_logs
            assert isinstance(positions[i], float)
            assert isinstance(velocities[i], float)
            assert isinstance(fuels[i], float)
            assert isinstance(times[i], float)

    def test_plot_history(self):
        """Test that plot_history returns a figure"""
        fig = self.starship.plot_history(show_destination=False)
        assert isinstance(fig, plt.Figure)
        legend = fig.axes[2].get_legend()
        assert legend is not None
        assert [text.get_text() for text in legend.get_texts()] == ['Mission trajectory']
        plt.close()

    @pytest.mark.parametrize('direction', [1, -1])
    def test_sail_out(self, direction):
        sail_area_density = 0.00003 * kg / m ** 2  # Carbon nanotube sheets
        sail_radius = 6000 * km
        sail_mass = sail_radius ** 2 * np.pi * sail_area_density
        solar_sail = SolarSail(sail_mass, sail_radius, reflectivity=0.98)
        initial_distance = 0.02 * astronomical_unit
        self.starship.solar_sail = solar_sail
        self.starship.position = direction * initial_distance
        self.starship.sail(None,
                           position_of_star=0.0 * m)
        expected_velocity = direction * 0.9 * self.starship.solar_sail.final_velocity(
            self.starship.total_mass() - solar_sail.sail_mass,
            initial_distance,
        )
        assert abs((self.starship.velocity - expected_velocity)
                   / expected_velocity) < 0.1
        assert direction * self.starship.position / astronomical_unit > 1.0e-2

    @pytest.mark.parametrize('direction', [1, -1])
    def test_sail_decelerate(self, direction):
        sail_area_density = 0.00003 * kg / m ** 2  # Carbon nanotube sheets
        sail_radius = 6000 * km
        sail_mass = sail_radius ** 2 * np.pi * sail_area_density
        solar_sail = SolarSail(sail_mass, sail_radius, reflectivity=0.98)
        initial_distance = direction * -8.0 * astronomical_unit
        self.starship.position = initial_distance
        self.starship.solar_sail = solar_sail
        initial_velocity = 0.9 * self.starship.solar_sail.final_velocity(
            self.starship.total_mass() - solar_sail.sail_mass,
            initial_distance,
        ) * direction
        self.starship.velocity = initial_velocity
        self.starship.sail(None,
                           position_of_star=0.0 * m,
                           max_sail_time=100.00 * 3600 * 24 * 365 * s)
        assert abs(self.starship.velocity / initial_velocity) < 1.0e-3

    @pytest.mark.parametrize('direction', [1, -1])
    def test_sail_decelerate_destination(self, direction):
        sail_area_density = 0.00003 * kg / m ** 2  # Carbon nanotube sheets
        sail_radius = 6000 * km
        sail_mass = sail_radius ** 2 * np.pi * sail_area_density
        solar_sail = SolarSail(sail_mass, sail_radius, reflectivity=0.98)
        total_distance = 4.244 * ly
        initial_distance = total_distance + direction * -8.0 * astronomical_unit
        self.starship.position = initial_distance
        self.starship.solar_sail = solar_sail
        initial_velocity = 0.9 * self.starship.solar_sail.final_velocity(
            self.starship.total_mass() - solar_sail.sail_mass,
            initial_distance,
        ) * direction
        self.starship.velocity = initial_velocity
        self.starship.sail(0.0 * c,
                           position_of_star=total_distance)
        assert abs(self.starship.velocity) / initial_velocity < 1.0e-3


    @pytest.mark.parametrize('direction', [1, -1])
    def test_sail_accel_deccel(self, direction):
        sail_area_density = 0.00003 * kg / m ** 2  # Carbon nanotube sheets
        sail_radius = 6000 * km
        sail_mass = sail_radius ** 2 * np.pi * sail_area_density
        solar_sail = SolarSail(sail_mass, sail_radius, reflectivity=0.98)
        initial_distance = 0.02 * astronomical_unit
        self.starship.position = direction * initial_distance
        self.starship.solar_sail = solar_sail
        self.starship.sail(None,
                           position_of_star=0.0 * m)
        self.starship.position *= -1.0
        self.starship.sail(None,
                           position_of_star=0.0 * m)
        assert abs(self.starship.velocity / c) < 1.0e-5
        assert direction * self.starship.position / m < 1.0e3
        assert int(np.sign(self.starship.position / m)) == -1 * direction

    @pytest.mark.parametrize('velocity_direction', [1, -1])
    @pytest.mark.parametrize('accel_direction', [1, -1])
    def test_swim(self, velocity_direction, accel_direction):
        power_delivered = 1.0e13 * kg * m ** 2 / s ** 3
        pusher_area = 2.0e19 * m ** 2
        swim_time = 1.0 * year
        swimmer = Swimmer(pusher_area)
        initial_velocity = velocity_direction * 0.01 * c
        self.starship.velocity = initial_velocity
        self.starship.swimmer = swimmer
        self.starship.swim(
            power_delivered,
            swim_time,
            direction=accel_direction
        )

        assert np.sign(self.starship.velocity / (m / s)
                       - initial_velocity / (m / s)) == accel_direction

    def test_gravitational_escape_velocity_correction(self):
        """Test that source escape velocity correction requires additional fuel burn"""
        ship_with_gravity = Starship(self.payload_mass, {'main': Engine(self.fuel_mass)})
        ship_no_gravity = Starship(self.payload_mass, {'main': Engine(self.fuel_mass)})

        target_v = 0.005 * c
        ship_with_gravity.accelerate(target_velocity=target_v, include_gravity=True)
        ship_no_gravity.accelerate(target_velocity=target_v, include_gravity=False)

        assert ship_with_gravity.fuel_mass() / kg < ship_no_gravity.fuel_mass() / kg

    def test_destination_gravitational_deceleration_correction(self):
        """Test that destination star gravity requires additional braking fuel"""
        ship_with_gravity = Starship(self.payload_mass, {'main': Engine(self.fuel_mass)})
        ship_no_gravity = Starship(self.payload_mass, {'main': Engine(self.fuel_mass)})

        initial_v = 0.005 * c
        ship_with_gravity.velocity = initial_v
        ship_no_gravity.velocity = initial_v
        ship_with_gravity.position = ship_with_gravity.destination_distance
        ship_no_gravity.position = ship_no_gravity.destination_distance

        ship_with_gravity.accelerate(target_velocity=0 * m / s, direction=-1, include_gravity=True)
        ship_no_gravity.accelerate(target_velocity=0 * m / s, direction=-1, include_gravity=False)

        assert ship_with_gravity.fuel_mass() / kg < ship_no_gravity.fuel_mass() / kg

    def test_sail_destination_star(self):
        """Test that sailing at destination star uses destination stellar properties"""
        proxima_luminosity = 6.5e23 * watt
        sail = SolarSail(0.1 * kg, 1000.0 * m)
        ship = Starship(self.payload_mass,
                        {'main': Engine(self.fuel_mass)},
                        solar_sail=sail,
                        destination_stellar_luminosity=proxima_luminosity)
        ship.position = ship.destination_distance + 0.1 * astronomical_unit
        ship.sail(target_velocity=None, position_of_star=ship.destination_distance)
        assert ship.time / s > 0

    def test_keyword_only_arguments_enforcement(self):
        """Test that methods require keyword arguments for optional configuration parameters"""
        # Starship.__init__ requires kwargs after payload_mass, engines
        with pytest.raises(TypeError):
            Starship(self.payload_mass, {'main': Engine(self.fuel_mass)}, 100 * m / s)  # pylint: disable=too-many-positional-arguments

        # Starship.accelerate requires kwargs after engine_name, target_velocity
        with pytest.raises(TypeError):
            self.starship.accelerate('main', 100 * m / s, 1000 * kg)  # pylint: disable=too-many-positional-arguments

        # Starship.sail requires kwargs after target_velocity
        with pytest.raises(TypeError):
            self.starship.sail(0.0 * m / s, 0.0 * m)  # pylint: disable=too-many-positional-arguments

    def test_resolve_star_properties(self):
        """Test helper resolving stellar mass and luminosity for origin and destination"""
        dest_mass = 2.0 * solar_mass
        dest_lum = 5.0e26 * watt
        ship = Starship(self.payload_mass,
                        {'main': Engine(self.fuel_mass)},
                        destination_star_mass=dest_mass,
                        destination_stellar_luminosity=dest_lum)

        # Source star (origin)
        m_src, l_src = ship._resolve_star_properties(0.0 * m, None, None)  # pylint: disable=protected-access
        assert m_src == ship.source_star_mass
        assert l_src == ship.source_stellar_luminosity

        # Destination star
        m_dest, l_dest = ship._resolve_star_properties(  # pylint: disable=protected-access
            ship.destination_distance, None, None)
        assert m_dest == dest_mass
        assert l_dest == dest_lum

        # Explicit overrides
        custom_mass = 0.5 * solar_mass
        custom_lum = 1.0e25 * watt
        m_custom, l_custom = ship._resolve_star_properties(  # pylint: disable=protected-access
            0.0 * m, custom_mass, custom_lum)
        assert m_custom == custom_mass
        assert l_custom == custom_lum

    def test_fuel_mass_generator(self):
        """Test fuel_mass correctly calculates sum with generator expression"""
        ship = Starship(self.payload_mass, {
            'e1': Engine(100.0 * kg),
            'e2': Engine(250.0 * kg),
            'e3': Engine(50.0 * kg)
        })
        assert float(ship.fuel_mass() / kg) == pytest.approx(400.0)

    def test_sail_zero_initial_distance_raises(self):
        """Test that sailing with position at star center raises ValueError"""
        sail = SolarSail(1.0 * kg, 100.0 * m)
        self.starship.solar_sail = sail
        self.starship.position = 0.0 * m
        with pytest.raises(ValueError, match="singularity at star center"):
            self.starship.sail(position_of_star=0.0 * m)

    def test_sail_invalid_max_sail_time_raises(self):
        """Test that non-positive max_sail_time raises ValueError"""
        sail = SolarSail(1.0 * kg, 100.0 * m)
        self.starship.solar_sail = sail
        self.starship.position = 1.0 * astronomical_unit
        with pytest.raises(ValueError, match="max_sail_time must be positive"):
            self.starship.sail(position_of_star=0.0 * m, max_sail_time=0.0 * s)

    def test_sail_solver_failure_raises(self, monkeypatch):
        """Test that solve_ivp failure raises NumericalIntegrationError"""
        sail = SolarSail(1.0 * kg, 100.0 * m)
        self.starship.solar_sail = sail
        self.starship.position = 1.0 * astronomical_unit

        class FailedResult:  # pylint: disable=too-few-public-methods
            """Simulate solver failure"""
            success = False
            status = -1
            message = "Step size became too small."

        import scipy.integrate  # pylint: disable=import-outside-toplevel
        monkeypatch.setattr(scipy.integrate, "solve_ivp", lambda *args, **kwargs: FailedResult())
        with pytest.raises(NumericalIntegrationError,
                           match="Numerical integration for solar sailing failed"):
            self.starship.sail(position_of_star=0.0 * m)

    def test_sail_solver_non_finite_solution_raises(self, monkeypatch):
        """Test that solve_ivp returning NaN/Inf raises NumericalIntegrationError"""
        sail = SolarSail(1.0 * kg, 100.0 * m)
        self.starship.solar_sail = sail
        self.starship.position = 1.0 * astronomical_unit

        class NanResult:  # pylint: disable=too-few-public-methods
            """Simulate NaN solution output"""
            success = True
            status = 0
            message = "Success"
            t = np.array([0.0, 10.0])
            y = np.array([[np.nan, 1.0], [0.0, 0.0]])

        import scipy.integrate  # pylint: disable=import-outside-toplevel
        monkeypatch.setattr(scipy.integrate, "solve_ivp", lambda *args, **kwargs: NanResult())
        with pytest.raises(NumericalIntegrationError, match="non-finite values"):
            self.starship.sail(position_of_star=0.0 * m)

    def test_sail_configurable_solver_settings(self):
        """Test configuring rtol, atol, method, and max_step in sail"""
        sail = SolarSail(1.0 * kg, 100.0 * m)
        self.starship.solar_sail = sail
        self.starship.position = 1.0 * astronomical_unit
        self.starship.sail(
            position_of_star=0.0 * m,
            max_sail_time=3600.0 * s,
            rtol=1e-8,
            atol=1e-10,
            method='Radau',
            max_step=100.0
        )
        assert self.starship.time / s > 0

    def test_swim_invalid_time_and_failure(self, monkeypatch):
        """Test swim validation and error handling"""
        swimmer = Swimmer(1.0e19 * m ** 2)
        self.starship.swimmer = swimmer
        with pytest.raises(ValueError, match="swim_time must be positive"):
            self.starship.swim(1.0e10 * watt, -10.0 * s)

        class FailedResult:  # pylint: disable=too-few-public-methods
            """Simulate solver failure"""
            success = False
            status = -1
            message = "Integration step failed."

        import scipy.integrate  # pylint: disable=import-outside-toplevel
        monkeypatch.setattr(scipy.integrate, "solve_ivp", lambda *args, **kwargs: FailedResult())
        with pytest.raises(NumericalIntegrationError,
                           match="Numerical integration for SWIMMER failed"):
            self.starship.swim(1.0e10 * watt, 10.0 * s)

