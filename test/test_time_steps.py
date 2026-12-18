import numpy as np
import pytest

from simple_scenario import CR_AVAILABLE, EgoConfiguration, Scenario, Vehicle
from simple_scenario.road import StraightSegment, SyntheticRoad
from simple_scenario.trajectory import count_steps


def create_vehicle(**kwargs):
    return Vehicle(7, start_lanelet_id=1000, start_s=0, start_t=0, v0=10, **kwargs)


def create_scenario(vehicle, duration):
    ego_configuration = EgoConfiguration(
        start_lanelet_id=1000, start_s=0, start_t=0, target_s=400, target_t=0
    )
    road = SyntheticRoad(2, 3.75, [StraightSegment(500)])
    return Scenario("test", road, ego_configuration, [vehicle], duration)


def test_count_steps():
    # Many of these are slightly below the whole number, e.g. 4.3 / 0.1 = 42.99999999999999
    for dt in (0.1, 0.04, 0.05, 0.01):
        assert [count_steps(round(n * dt, 2), dt) for n in range(3000)] == list(
            range(3000)
        )

    # Incomplete steps do not count
    assert count_steps(0.19, 0.1) == 1


def test_all_parts_have_the_same_number_of_steps(tmp_path):
    scenario = create_scenario(create_vehicle(), 4.3)

    assert scenario.n_steps == 43
    assert scenario.vehicles[0].x.shape == (43,)
    scenario.render(tmp_path, timestep=scenario.step_end, dpi=10)

    if CR_AVAILABLE:
        cr_interface = scenario.get_cr_interface()
        goal_state = cr_interface.planning_problem.goal.state_list[0]
        assert goal_state.time_step.end == 43
        obstacle = cr_interface.scenario.dynamic_obstacles[0]
        assert obstacle.prediction.final_time_step == 42


def test_duration_of_the_vehicle():
    (vehicle,) = create_scenario(create_vehicle(duration=2.3), 4.3).vehicles
    assert np.count_nonzero(~np.isnan(vehicle.x)) == 23


@pytest.mark.parametrize("delay", [0.3, 2.3])
def test_delays(delay):
    (vehicle,) = create_scenario(
        create_vehicle(a0=1, a_delay=delay, lc_direction=1, lc_delay=delay), 6
    ).vehicles
    step = round(delay / 0.1)

    assert np.flatnonzero(vehicle.a)[0] == step
    # The vehicle is at the old lane at the start of the lane change
    assert np.flatnonzero(np.abs(np.diff(vehicle.y)) > 0)[0] == step
