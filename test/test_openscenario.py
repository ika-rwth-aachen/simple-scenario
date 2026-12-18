import numpy as np
import pytest

from simple_scenario import EgoConfiguration, Scenario, Vehicle
from simple_scenario.openscenario import create_openscenario
from simple_scenario.road import StraightSegment, SyntheticRoad


def create_document(*, vehicle=None, controller=None, **kwargs):
    ego_configuration = EgoConfiguration(
        start_lanelet_id=1000,
        start_s=10,
        start_t=0,
        v0=20,
        target_s=210,
        target_t=0,
        controller=controller,
    )
    vehicle = vehicle or create_vehicle()
    road = SyntheticRoad(2, 4, [StraightSegment(500)], x0=100)
    scenario = Scenario("test", road, ego_configuration, [vehicle], 4, **kwargs)
    return create_openscenario(scenario, "town.xodr").get_element()


def create_vehicle(**kwargs):
    return Vehicle(7, start_lanelet_id=1001, start_s=50, start_t=0, v0=20, **kwargs)


def get_event(document, name):
    return document.find(f".//Event[@name='{name}']")


def test_road_and_entities():
    document = create_document()

    assert document.find("RoadNetwork/LogicFile").get("filepath") == "town.xodr"
    names = [e.get("name") for e in document.findall("Entities/ScenarioObject")]
    assert names == ["ego_vehicle", "other_7"]


def test_trajectory():
    event = get_event(
        create_document(vehicle=create_vehicle(duration=2)), "Event_vehicle_7"
    )
    vertices = event.findall(".//Vertex")

    assert [float(v.get("time")) for v in vertices] == pytest.approx(
        np.arange(20) * 0.1
    )
    positions = [v.find("Position/WorldPosition") for v in vertices]
    assert [float(p.get("x")) for p in positions] == pytest.approx(
        150 + np.arange(20) * 2
    )
    assert {float(p.get("y")) for p in positions} == {-2}


@pytest.mark.parametrize("depends_on_ego", [False, True])
def test_depends_on_ego(depends_on_ego):
    """The vehicle waits at its start position until the ego vehicle moves."""
    document = create_document(vehicle=create_vehicle(depends_on_ego=depends_on_ego))

    event = get_event(document, "Event_vehicle_7")
    trigger = event.find("StartTrigger//EntityCondition/TraveledDistanceCondition")
    assert (trigger is not None) == depends_on_ego

    init = document.find(".//Init//Private[@entityRef='other_7']")
    assert (init.find(".//SpeedAction") is None) == depends_on_ego


@pytest.mark.parametrize("stop_on_ego_route_complete", [False, True])
def test_stop(stop_on_ego_route_complete):
    document = create_document(stop_on_ego_route_complete=stop_on_ego_route_complete)
    stop_trigger = document.find(".//Act/StopTrigger")

    time_condition = stop_trigger.find(".//SimulationTimeCondition")
    assert float(time_condition.get("value")) == 4

    route_condition = stop_trigger.find(".//StoryboardElementStateCondition")
    assert (route_condition is not None) == stop_on_ego_route_complete
    if stop_on_ego_route_complete:
        # The event has to exist, otherwise the simulation never stops
        name = route_condition.get("storyboardElementRef")
        assert get_event(document, name) is not None


def test_carla_metrics():
    metrics = [
        {"name": "criteria_DrivenDistanceTest"},
        {"name": "criteria_CollisionTest", "value": "1", "rule": "greaterThan"},
    ]
    document = create_document(carla_metrics=metrics)
    conditions = document.findall("Storyboard/StopTrigger//Condition")

    assert [c.get("name") for c in conditions] == [m["name"] for m in metrics]
    distance, collision = (c.find(".//ParameterCondition") for c in conditions)
    # By default, the ego vehicle has to drive 95 % of its route
    assert float(distance.get("value")) == pytest.approx(0.95 * 200)
    assert collision.get("value") == "1"
    assert collision.get("rule") == "greaterThan"


def test_controller():
    assert create_document().find(".//Controller") is None

    controller = create_document(controller="my_agent").find(".//Controller")
    properties = {
        p.get("name"): p.get("value") for p in controller.findall(".//Property")
    }
    assert properties == {"module": "my_agent", "initial_speed": "20"}
