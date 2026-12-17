from __future__ import annotations

import re
import warnings

import numpy as np

from loguru import logger
from typing import TYPE_CHECKING

from commonroad.common.file_writer import CommonRoadFileWriter, OverwriteExistingFile
from commonroad.common.reader.file_reader_xml import DynamicObstacleFactory
from commonroad.common.util import AngleInterval, FileFormat, Interval
from commonroad.planning.planning_problem import PlanningProblem, PlanningProblemSet
from commonroad.scenario.scenario import Scenario, ScenarioID, Tag
from commonroad.scenario.state import CustomState, InitialState
from commonroad.scenario.trajectory import Trajectory
from commonroad.scenario.obstacle import DynamicObstacle, ObstacleType
from commonroad.geometry.shape import Rectangle
from commonroad.planning.goal import GoalRegion
from commonroad.prediction.prediction import TrajectoryPrediction

from .lanelet_network_creator import LaneletNetworkCreator

from ..lanelet_network_wrapper import LaneletNetworkWrapper
from ..road.synthetic_road import SyntheticRoad
from ..trajectory import count_steps

if TYPE_CHECKING:
    from pathlib import Path
    from ..ego_configuration import EgoConfiguration
    from ..vehicle import Vehicle


class CommonroadInterface:
    """
    Interface to commonroad.
    Create scenario, planning problem set etc from concrete scenario
    """

    def __init__(
        self,
        simple_scenario_config: dict,
        ego_configuration: EgoConfiguration,
        vehicles: list[Vehicle],
        road: SyntheticRoad,
    ) -> None:
        logger.debug(
            f"Scenario '{simple_scenario_config['scenario_id']}': Create CR interface"
        )

        if not isinstance(road, SyntheticRoad):
            msg = f"Can only create a CR scenario with a SyntheticRoad, not with a {type(road).__name__}."
            raise NotImplementedError(msg)

        self._scenario_config = simple_scenario_config
        self._ego_configuration = ego_configuration
        self._vehicles = vehicles
        self._road = road

        # Result
        self._cr_scenario = None
        self._cr_planning_problem_set = None
        self._cr_planning_problem = None
        self._lanelet_network_wrapper = None
        self._speed_limit_kph = None

        self._compile()

    @property
    def scenario(self) -> Scenario:
        return self._cr_scenario

    @property
    def planning_problem_set(self) -> PlanningProblemSet:
        return self._cr_planning_problem_set

    @property
    def planning_problem(self) -> PlanningProblem:
        if self._cr_planning_problem is None:
            # Extract single planning problem from set
            planning_problems = list(
                self._cr_planning_problem_set.planning_problem_dict.values()
            )
            if len(planning_problems) != 1:
                msg = "Need exactly one planning problem"
                raise NotImplementedError(msg)
            self._cr_planning_problem = planning_problems[0]
        return self._cr_planning_problem

    @property
    def lanelet_network_wrapper(self) -> LaneletNetworkWrapper:
        if self._lanelet_network_wrapper is None:
            self._lanelet_network_wrapper = LaneletNetworkWrapper(
                self._cr_scenario.lanelet_network
            )
        return self._lanelet_network_wrapper

    @property
    def speed_limit_kph(self) -> float:
        if self._speed_limit_kph is None:
            self._speed_limit_kph = self.lanelet_network_wrapper.get_speed_limit_by_pos(
                *self.planning_problem.initial_state.position
            )
        return self._speed_limit_kph

    def _compile(self, configuration_id: int = 1) -> None:
        """
        More information: https://gitlab.lrz.de/tum-cps/commonroad-scenarios/-/blob/master/documentation/XML_commonRoad_2020a.pdf
        """

        # Init scenario object
        self._cr_scenario = self._create_cr_scenario_object(configuration_id)

        # Add everything to scenario
        # Layer 1: Road
        self._add_road_layer()

        # Layer 4: Moving object
        self._add_moving_objects_layer()

        # Add planning problem set
        self._cr_planning_problem_set = self._create_cr_planning_problem_set()

    def _generate_object_id(self) -> int:
        """Starts with 1."""
        return self._cr_scenario.generate_object_id()

    def _create_cr_scenario_object(self, configuration_id: int) -> Scenario:
        """Create ScenarioID object"""

        # ScenarioID
        # Test if the scenario_id is already a valid CR ID
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", category=UserWarning)
                scenario_id = ScenarioID.from_benchmark_id(
                    self._scenario_config["scenario_id"], "2020a"
                )
        except UserWarning:
            map_name = f"{self._scenario_config['scenario_id']}"
            obstacle_behaviour = (
                "T"  # Single Trajectories (P=Predicted, S=Set-based Occupancy)
            )
            scenario_id = ScenarioID(
                configuration_id=configuration_id,
                map_name=map_name,
                map_id=1,
                obstacle_behavior=obstacle_behaviour,
                prediction_id=1,
            )

        # Scenario
        scenario_dt = self._scenario_config["dt"]
        author = "simple_scenario"
        affiliation = "ika"
        source = "synthetical"
        tags = {Tag.HIGHWAY}  # crss.Tag.CRITICAL
        scenario = Scenario(
            scenario_dt,
            scenario_id=scenario_id,
            author=author,
            tags=tags,
            affiliation=affiliation,
            source=source,
        )

        return scenario

    def _add_road_layer(self) -> None:
        lanelet_network_creator = LaneletNetworkCreator(self._road)

        self._cr_scenario.add_objects(lanelet_network_creator.lanelet_network)

    def _add_moving_objects_layer(self) -> None:
        """
        Create one dynamic obstacle per vehicle.

        The ids are different, but the obstacles have the same order as the vehicles.
        """
        logger.debug("Create moving objects")

        if self._vehicles is None:
            logger.debug("No moving objects.")
            return

        for vehicle in self._vehicles:
            logger.debug("Create moving object with id: {}", vehicle.id)
            self._cr_scenario.add_objects(self._create_dynamic_obstacle(vehicle))

    def _create_dynamic_obstacle(self, vehicle: Vehicle) -> DynamicObstacle:
        timesteps = np.flatnonzero(~np.isnan(vehicle.x))
        if timesteps.size == 0:
            msg = f"Vehicle {vehicle.id} has no trajectory, so it cannot be exported to CR."
            raise ValueError(msg)

        object_id = self._generate_object_id()
        shape = Rectangle(width=vehicle.width, length=vehicle.length)

        # The initial state must be an InitialState, the trajectory states must not
        initial_state, *states = (
            (InitialState if i == 0 else CustomState)(
                position=np.array([vehicle.x[timestep], vehicle.y[timestep]]),
                velocity=vehicle.v[timestep],
                orientation=vehicle.heading[timestep],
                yaw_rate=0.0,
                slip_angle=0.0,
                time_step=int(timestep),
            )
            for i, timestep in enumerate(timesteps)
        )

        lanelet_network = self._cr_scenario.lanelet_network

        # CR does not allow empty trajectories
        prediction = None
        if states:
            # Assign the lanelets as the CR file reader does.
            # find_obstacle_shape_lanelets also adds the obstacle id to the lanelets, but this is not written to the xml.
            shape_lanelet_assignment = (
                DynamicObstacleFactory.find_obstacle_shape_lanelets(
                    initial_state, states, lanelet_network, object_id, shape
                )
            )
            center_lanelet_assignment = (
                DynamicObstacleFactory.find_obstacle_center_lanelets(
                    initial_state, states, lanelet_network
                )
            )
            prediction = TrajectoryPrediction(
                trajectory=Trajectory(states[0].time_step, states),
                shape=shape,
                center_lanelet_assignment=center_lanelet_assignment,
                shape_lanelet_assignment=shape_lanelet_assignment,
            )

        rotated_shape = shape.rotate_translate_local(
            initial_state.position, initial_state.orientation
        )

        return DynamicObstacle(
            obstacle_id=object_id,
            obstacle_type=ObstacleType.CAR,
            obstacle_shape=shape,
            initial_state=initial_state,
            prediction=prediction,
            initial_center_lanelet_ids=set(
                lanelet_network.find_lanelet_by_position([initial_state.position])[0]
            ),
            initial_shape_lanelet_ids=set(
                lanelet_network.find_lanelet_by_shape(rotated_shape)
            ),
        )

    def _create_cr_planning_problem_set(self) -> PlanningProblemSet:
        # Read from scenario info
        duration = self._scenario_config["duration"]
        dt = self._scenario_config["dt"]

        # Create
        planning_problem_id = self._generate_object_id()

        # Ego initial state
        ego_initial_state = InitialState(
            position=np.array(
                [self._ego_configuration.start_x, self._ego_configuration.start_y]
            ),
            velocity=0.0
            if self._ego_configuration.v0 is None
            else self._ego_configuration.v0,
            orientation=self._ego_configuration.start_heading,
            yaw_rate=0.0,
            slip_angle=0.0,
            time_step=0,
        )

        # Goal regions
        goal_states = []

        max_time_step = count_steps(duration, dt)

        goal_shape = self._create_goal_shape()
        goal_area_theta = goal_shape.orientation

        road_end_goal_state = CustomState(
            position=goal_shape,
            time_step=Interval(0, max_time_step),
            orientation=AngleInterval(
                goal_area_theta - np.pi / 8, goal_area_theta + np.pi / 8
            ),
        )
        goal_states.append(road_end_goal_state)

        goal_region = GoalRegion(goal_states)

        # To planning problem and pp set
        planning_problem = PlanningProblem(
            planning_problem_id, ego_initial_state, goal_region
        )
        # CR only accepts a planning problem with velocity, but v0 is optional here (e.g. to check the feasibility).
        # So do not pretend to know it.
        planning_problem.initial_state.velocity = self._ego_configuration.v0
        planning_problem_set = PlanningProblemSet([planning_problem])

        self._cr_planning_problem_set = planning_problem_set

        return self._cr_planning_problem_set

    def _create_goal_shape(self) -> Rectangle:
        """
        Create a slim rectangle at the target of the ego vehicle that covers all lanes.

        The target is given along its lanelet, which is longer or shorter than the ref line in a curve.
        So its position is used to find it on the ref line.
        """
        length = 0.1
        width = self._road.width
        target = np.array(
            [self._ego_configuration.target_x, self._ego_configuration.target_y]
        )

        ref_line = self._road.array2linestring(self._road.ref_line)
        s, _ = self._road.from_cart_to_frenet(ref_line, *target)

        ds = 0.5
        x, y = self._road.from_frenet_to_cart(
            ref_line,
            np.array([max(s - ds, 0), s, min(s + ds, self._road.ref_line_length)]),
            np.array([0, -width / 2, 0], dtype=float),
        )
        theta = np.arctan2(y[2] - y[0], x[2] - x[0])
        center = np.array([x[1], y[1]])

        return Rectangle(length=length, width=width, orientation=theta, center=center)

    @property
    def _xml_file_stem(self) -> str:
        """
        File name of the xml, based on the original scenario id.

        The CR scenario id is not used, because CR removes all special characters from it. Different scenarios
        could end up with the same file name.
        """
        scenario_id = self._scenario_config["scenario_id"]
        if re.fullmatch(r"(C-)?[A-Z]{3}_.+-\d+(_\d+(_[STPI](-\d+)+)?)?", scenario_id):
            return scenario_id
        return f"ZAM_{scenario_id}-0_0_T-0"

    def to_xml(self, xml_save_dir: Path) -> Path:
        xml_save_path = xml_save_dir / f"{self._xml_file_stem}.xml"

        if self._ego_configuration.v0 is None:
            msg = "The ego configuration needs v0 to export the scenario to cr xml."
            raise ValueError(msg)

        logger.info("Write scenario to cr xml: {}", xml_save_path)
        file_writer = CommonRoadFileWriter(
            self._cr_scenario,
            self._cr_planning_problem_set,
            file_format=FileFormat.XML,
        )
        file_writer.write_to_file(
            str(xml_save_path), OverwriteExistingFile.SKIP, check_validity=True
        )

        return xml_save_path
