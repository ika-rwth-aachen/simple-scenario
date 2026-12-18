from __future__ import annotations

import numpy as np

from scenariogeneration import xosc
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

    from .scenario import Scenario
    from .vehicle import Vehicle


def create_openscenario(scenario: Scenario, odr_path: str | Path) -> xosc.Scenario:
    r"""
    Create an OpenSCENARIO document for esmini and CARLA.

    Inspired by https://gitlab.ika.rwth-aachen.de/scenario-based-validation/smartervalidation/-/blob/MA-Warmuth/smartervalidation/simulation/esmini_simulation.py?ref_type=heads#L81

    Idea: OSC file consists of just one story that includes FollowTrajectoryActions for all vehicles in the scenario.

    xosc+xodr files need to be placed together into a subfolder in esminis resource folder

    Run by `esmini --osc "D:\Programme\esmini-2.37.10\resources\test_openx_export_default\test.xosc" --window 60 60 1024 576`

    odr_path: OpenDRIVE file or name of the map in the simulator
    """
    return _OpenScenarioCreator(scenario).create(odr_path)


class _OpenScenarioCreator:
    def __init__(self, scenario: Scenario) -> None:
        self._scenario = scenario
        self._ego = scenario.ego_configuration

    def create(self, odr_path: str | Path) -> xosc.Scenario:
        vehicle_catalog_path = "../xosc/Catalogs/Vehicles"
        model_blue_car_path = "../models/car_blue.osgb"
        model_red_car_path = "../models/car_red.osgb"

        scenario_parameters = xosc.ParameterDeclarations()

        catalog = xosc.Catalog()
        catalog.add_catalog("VehicleCatalog", vehicle_catalog_path)

        road_network = xosc.RoadNetwork(roadfile=str(odr_path))

        entities = self._create_entities(model_blue_car_path, model_red_car_path)
        init, step_time = self._create_init()
        storyboard = self._create_storyboard(init)
        story = self._create_story(step_time)
        storyboard.add_story(story)

        osc_scenario = xosc.Scenario(
            name=self._scenario.id,
            author="simple_scenario",
            parameters=scenario_parameters,
            entities=entities,
            storyboard=storyboard,
            roadnetwork=road_network,
            catalog=catalog,
            osc_minor_version=1,
        )

        return osc_scenario

    def _create_entities(
        self,
        model_blue_car_path: str,
        model_red_car_path: str,
    ) -> xosc.Entities:
        entities = xosc.Entities()

        ego_boundingbox = xosc.BoundingBox(
            width=self._ego.width,
            length=self._ego.length,
            height=1.8,
            x_center=2.0,
            y_center=0,
            z_center=0.9,
        )
        ego_front_axle = xosc.Axle(0.523598775598, 0.8, 1.68, 2.98, 0.4)
        ego_rear_axle = xosc.Axle(0.523598775598, 0.8, 1.68, 0, 0.4)
        ego_vehicle_object = xosc.Vehicle(
            name="car_white",
            vehicle_type=xosc.VehicleCategory.car,
            boundingbox=ego_boundingbox,
            frontaxle=ego_front_axle,
            rearaxle=ego_rear_axle,
            max_speed=self._ego.v_lon_max,
            max_acceleration=self._ego.a_lon_max,
            max_deceleration=-self._ego.a_lon_min,
        )
        ego_vehicle_object.add_property_file(model_blue_car_path)
        ego_vehicle_id = "ego_vehicle"
        ego_vehicle_object.add_property("model_id", "ego")
        ego_vehicle_object.add_property("type", ego_vehicle_id)

        entities.add_scenario_object(ego_vehicle_id, ego_vehicle_object)

        max_acceleration = 9.81
        max_deceleration = 9.81

        for vehicle in self._scenario.vehicles:
            vehicle_boundingbox = xosc.BoundingBox(
                width=vehicle.width,
                length=vehicle.length,
                height=1.5,
                x_center=1.3,
                y_center=0,
                z_center=0.8,
            )
            vehicle_front_axle = xosc.Axle(0.523598775598, 0.8, 1.68, 2.98, 0.4)
            vehicle_rear_axle = xosc.Axle(0.523598775598, 0.8, 1.68, 0, 0.4)

            vehicle_object = xosc.Vehicle(
                name="car_red",
                vehicle_type=xosc.VehicleCategory.car,
                boundingbox=vehicle_boundingbox,
                frontaxle=vehicle_front_axle,
                rearaxle=vehicle_rear_axle,
                max_speed=69,
                max_acceleration=max_acceleration,
                max_deceleration=max_deceleration,
            )
            vehicle_object.add_property_file(model_red_car_path)
            vehicle_object.add_property("model_id", f"other_{vehicle.id}")
            vehicle_object.add_property("type", "other_vehicle")
            entities.add_scenario_object(f"other_{vehicle.id}", vehicle_object)

        return entities

    @staticmethod
    def _create_world_position(
        x: float,
        y: float,
        *,
        h: float | None = None,
        z: float | None = None,
    ) -> xosc.WorldPosition:
        kwargs = {}
        if h is not None:
            kwargs["h"] = h
        if z is not None:
            kwargs["z"] = z
        return xosc.WorldPosition(x, y, **kwargs)

    def _create_init(
        self,
    ) -> tuple[xosc.Init, xosc.TransitionDynamics]:
        init = xosc.Init()
        step_time = xosc.TransitionDynamics(
            xosc.DynamicsShapes.step, xosc.DynamicsDimension.time, 1
        )

        ego_initial_speed_action = xosc.AbsoluteSpeedAction(self._ego.v0, step_time)
        init.add_init_action("ego_vehicle", ego_initial_speed_action)

        ego_start_x, ego_start_y, ego_start_heading = (
            self._scenario.road.from_llt_local_to_opendrive_local(
                self._ego.start.x,
                self._ego.start.y,
                self._ego.start_heading,
            )
        )
        ego_start_position_action = xosc.TeleportAction(
            self._create_world_position(
                ego_start_x,
                ego_start_y,
                h=ego_start_heading,
                z=self._ego.start.z,
            )
        )
        init.add_init_action("ego_vehicle", ego_start_position_action)

        if self._ego.controller:
            controller_value = self._ego.controller
            controller_props = xosc.Properties()
            controller_props.add_property(name="module", value=controller_value)

            controller_props.add_property(
                name="initial_speed",
                value=str(self._ego.v0),
            )
            controller = xosc.Controller("CustomController", controller_props)

            ego_override_controller_value_action = xosc.OverrideControllerValueAction()
            ego_override_controller_value_action.throttle_active = False
            ego_override_controller_value_action.brake_active = False
            ego_override_controller_value_action.gear_active = False

            ego_controller_action = xosc.ControllerAction(
                assignControllerAction=xosc.AssignControllerAction(
                    controller=controller
                ),
                overrideControllerValueAction=ego_override_controller_value_action,
            )
            init.add_init_action("ego_vehicle", ego_controller_action)

        for vehicle in self._scenario.vehicles:
            if not vehicle.depends_on_ego:
                vehicle_initial_speed_action = xosc.AbsoluteSpeedAction(
                    vehicle.v0, step_time
                )
                init.add_init_action(
                    f"other_{vehicle.id}", vehicle_initial_speed_action
                )

            xodr_local_x, xodr_local_y, xodr_local_heading = (
                self._scenario.road.from_llt_local_to_opendrive_local(
                    vehicle.x[0], vehicle.y[0], vehicle.heading[0]
                )
            )
            vehicle_initial_position_action = xosc.TeleportAction(
                self._create_world_position(
                    xodr_local_x,
                    xodr_local_y,
                    h=xodr_local_heading,
                    z=vehicle.start.z,
                )
            )
            init.add_init_action(f"other_{vehicle.id}", vehicle_initial_position_action)

        return init, step_time

    def _create_storyboard(self, init: xosc.Init) -> xosc.StoryBoard:
        if self._scenario.carla_metrics:
            stoptrigger_storyboard = xosc.ConditionGroup("stop")
            for test in self._scenario.carla_metrics:
                name = test["name"]
                delay = float(test["delay"]) if test.get("delay") else 0.0
                condition_edge = (
                    getattr(xosc.ConditionEdge, test["conditionEdge"])
                    if test.get("conditionEdge")
                    else xosc.ConditionEdge.rising
                )
                reference_parameter = (
                    test["parameterRef"] if test.get("parameterRef") else ""
                )
                value = int(test["value"]) if test.get("value") else 0
                rule = (
                    getattr(xosc.Rule, test["rule"])
                    if test.get("rule")
                    else xosc.Rule.lessThan
                )

                if name == "criteria_DrivenDistanceTest" and value == 0.0:
                    value = 0.95 * self._ego.route_length

                stoptrigger = xosc.ValueTrigger(
                    name,
                    delay,
                    condition_edge,
                    xosc.ParameterCondition(reference_parameter, value, rule),
                    "stop",
                )
                stoptrigger_storyboard.add_condition(stoptrigger)

            return xosc.StoryBoard(init, stoptrigger_storyboard)

        return xosc.StoryBoard(init)

    def _create_story(self, step_time: xosc.TransitionDynamics) -> xosc.Story:
        storyparam = xosc.ParameterDeclarations()
        story = xosc.Story(f"Act_scenario_{self._scenario.id}", storyparam)

        stoptrigger_act = self._create_stoptrigger_act()
        act = xosc.Act(f"Act_scenario_{self._scenario.id}", stoptrigger=stoptrigger_act)

        self._add_ego_route_to_act(act)

        for vehicle in self._scenario.vehicles:
            self._add_vehicle_follow_trajectory(act, vehicle, step_time)

        story.add_act(act)

        return story

    def _create_stoptrigger_act(self) -> xosc.Trigger:
        stoptrigger_act = xosc.Trigger("stop")
        stoptrigger_time = xosc.ValueTrigger(
            "StoptriggerTime",
            0,
            xosc.ConditionEdge.rising,
            xosc.SimulationTimeCondition(
                self._scenario.duration, xosc.Rule.greaterThan
            ),
            triggeringpoint="stop",
        )
        stoptrigger_time_group = xosc.ConditionGroup("stop")
        stoptrigger_time_group.add_condition(stoptrigger_time)
        stoptrigger_act.add_conditiongroup(stoptrigger_time_group)

        if self._scenario.stop_on_ego_route_complete:
            stoptrigger_ego_route_done = xosc.ValueTrigger(
                "StoptriggerEgoRoute",
                0,
                xosc.ConditionEdge.rising,
                xosc.StoryboardElementStateCondition(
                    xosc.StoryboardElementType.event,
                    "Event_ego_vehicle",
                    xosc.StoryboardElementState.completeState,
                ),
                triggeringpoint="stop",
            )
            stoptrigger_route_group = xosc.ConditionGroup("stop")
            stoptrigger_route_group.add_condition(stoptrigger_ego_route_done)
            stoptrigger_act.add_conditiongroup(stoptrigger_route_group)

        return stoptrigger_act

    def _add_ego_route_to_act(self, act: xosc.Act) -> None:
        maneuver_group = xosc.ManeuverGroup("ManeuverGroup_ego_vehicle")
        maneuver_group.add_actor("ego_vehicle")

        maneuver = xosc.Maneuver("Maneuver_ego_vehicle")
        event = xosc.Event("Event_ego_vehicle", xosc.Priority.parallel)

        ego_route = xosc.Route("Route_ego_vehicle", closed=False)

        ego_start_x, ego_start_y, ego_start_heading = (
            self._scenario.road.from_llt_local_to_opendrive_local(
                self._ego.start.x,
                self._ego.start.y,
                self._ego.start_heading,
            )
        )
        ego_target_x, ego_target_y = (
            self._scenario.road.from_llt_local_to_opendrive_local(
                self._ego.target.x,
                self._ego.target.y,
            )
        )

        vehicle_position = self._create_world_position(
            ego_start_x,
            ego_start_y,
            h=ego_start_heading,
            z=self._ego.start.z,
        )
        ego_route.add_waypoint(vehicle_position, "shortest")

        vehicle_position = self._create_world_position(
            ego_target_x,
            ego_target_y,
            z=self._ego.start.z,
        )
        ego_route.add_waypoint(vehicle_position, "shortest")

        action = xosc.AssignRouteAction(ego_route)
        event.add_action("AssignRouteAction_ego_vehicle", action)

        maneuver.add_event(event)
        maneuver_group.add_maneuver(maneuver)
        act.add_maneuver_group(maneuver_group)

    def _add_vehicle_follow_trajectory(
        self,
        act: xosc.Act,
        vehicle: Vehicle,
        step_time: xosc.TransitionDynamics,
    ) -> None:
        maneuver_group = xosc.ManeuverGroup(f"ManeuverGroup_vehicle_{vehicle.id}")
        maneuver_group.add_actor(f"other_{vehicle.id}")

        maneuver = xosc.Maneuver(f"Maneuver_vehicle_{vehicle.id}")
        event = xosc.Event(f"Event_vehicle_{vehicle.id}", xosc.Priority.overwrite)

        vehicle_trajectory = xosc.Trajectory(
            f"Trajectory_vehicle_{vehicle.id}", closed=False
        )

        vehicle_positions = []
        valid_indices = np.where(~np.isnan(vehicle.x))[0]
        if valid_indices.size == 0:
            return
        for i in valid_indices:
            xodr_local_x, xodr_local_y, xodr_local_heading = (
                self._scenario.road.from_llt_local_to_opendrive_local(
                    vehicle.x[i], vehicle.y[i], vehicle.heading[i]
                )
            )
            vehicle_position = self._create_world_position(
                xodr_local_x,
                xodr_local_y,
                h=xodr_local_heading,
                z=vehicle.start.z,
            )
            vehicle_positions.append(vehicle_position)

        vehicle_step_times = (valid_indices * self._scenario.dt).tolist()
        vehicle_polyline = xosc.Polyline(vehicle_step_times, vehicle_positions)
        vehicle_trajectory.add_shape(vehicle_polyline)

        vehicle_follow_trajectory_action = xosc.FollowTrajectoryAction(
            vehicle_trajectory,
            xosc.FollowingMode.position,
            reference_domain=xosc.ReferenceContext.absolute,
            scale=1,
            offset=0,
        )
        event.add_action(
            f"FollowTrajectoryAction_vehicle_{vehicle.id}",
            vehicle_follow_trajectory_action,
        )

        if vehicle.depends_on_ego:
            vehicle_speed_action = xosc.AbsoluteSpeedAction(vehicle.v0, step_time)
            event.add_action(
                f"SpeedAction_vehicle_{vehicle.id}",
                vehicle_speed_action,
            )

            condition = xosc.EntityTrigger(
                f"EntityDistanceCondition_vehicle_{vehicle.id}",
                0,
                xosc.ConditionEdge.rising,
                xosc.TraveledDistanceCondition(1.0),
                "ego_vehicle",
                xosc.TriggeringEntitiesRule.any,
            )

            condition_group = xosc.ConditionGroup()
            condition_group.add_condition(condition)

            start_trigger = xosc.Trigger("start")
            start_trigger.add_conditiongroup(condition_group)
            event.add_trigger(start_trigger)

        maneuver.add_event(event)
        maneuver_group.add_maneuver(maneuver)
        act.add_maneuver_group(maneuver_group)
