import numpy as np
import pytest

from simple_scenario import CR_AVAILABLE, EgoConfiguration, Scenario, Vehicle
from simple_scenario.road import StraightSegment, SyntheticRoad

pytestmark = pytest.mark.skipif(
    not CR_AVAILABLE, reason="commonroad extra is not installed"
)

CENTER_Y = -1.875


def create_scenario(vehicles, **kwargs):
    road = SyntheticRoad(1, 3.75, [StraightSegment(500)])
    ego_configuration = EgoConfiguration(
        start_lanelet_id=1000, start_s=10, start_t=0, v0=20, target_s=400, target_t=0
    )
    return Scenario("test", road, ego_configuration, vehicles, duration=4, **kwargs)


def create_vehicle(vehicle_id, start_s):
    return Vehicle(vehicle_id, start_lanelet_id=1000, start_s=start_s, start_t=0, v0=20)


def create_vehicle_from_data(vehicle_id, first_step, x0, y=CENTER_Y):
    """
    A vehicle with 20 m/s that appears at first_step
    """
    n_steps = 40
    missing = np.arange(n_steps) < first_step
    x = x0 + 2.0 * (np.arange(n_steps) - first_step)
    return Vehicle.from_data(
        vehicle_id,
        x=np.where(missing, np.nan, x),
        y=np.where(missing, np.nan, y),
        heading=np.where(missing, np.nan, 0.0),
        v=np.where(missing, np.nan, 20.0),
        a=np.where(missing, np.nan, 0.0),
    )


def test_result_depends_on_the_requested_checks():
    scenario = create_scenario([create_vehicle(1, 50), create_vehicle(2, 52)])

    assert scenario.is_feasible(check_collision=False)
    assert not scenario.is_feasible()
    assert scenario.is_feasible(check_collision=False)


@pytest.mark.parametrize("check_feasibility", [False, True])
def test_result_is_calculated_once(monkeypatch, check_feasibility):
    calls = []
    original = Scenario.check_feasibility

    def count(self, *args, **kwargs):
        calls.append((args, kwargs))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Scenario, "check_feasibility", count)
    scenario = create_scenario(
        [create_vehicle(1, 50)], check_feasibility=check_feasibility
    )

    assert scenario.is_feasible()
    assert scenario.is_feasible()
    assert len(calls) == 1


def test_vehicle_that_appears_later_does_not_collide_before():
    # Vehicle 2 appears at x = 60, where vehicle 1 has been at the start
    vehicles = [
        create_vehicle_from_data(1, first_step=0, x0=60),
        create_vehicle_from_data(2, first_step=20, x0=60),
    ]
    assert create_scenario(vehicles, from_data=True).is_feasible()


def test_vehicle_that_appears_later_collides():
    vehicles = [
        create_vehicle_from_data(1, first_step=0, x0=60),
        create_vehicle_from_data(2, first_step=20, x0=101),
    ]
    assert not create_scenario(vehicles, from_data=True).is_feasible()


@pytest.mark.parametrize("first_step", [0, 20])
def test_vehicle_next_to_the_road(first_step):
    vehicle = create_vehicle_from_data(1, first_step=first_step, x0=60, y=20.0)
    assert not create_scenario([vehicle], from_data=True).is_feasible()
