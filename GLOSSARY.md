# simple-scenario

Describes highway test scenarios for automated driving: a road, the task of the ego vehicle and the behavior of the other vehicles.

## Language

**Lane**:
A strip of the road that vehicles drive along, without regard to how the map divides it.
_Avoid_: Track

**Lanelet**:
A section of a **Lane** in the map, with an ID, a left and a right line and a driving direction. A **Lane** consists of one or more lanelets.
_Avoid_: Lane, segment

**Lane path**:
Consecutive **Lanelets** of one **Lane** that a vehicle follows. It has one common center line.
_Avoid_: Route (which may include several **Lanes**), lanelet sequence

**Lane coordinates (s, t)**:
The position relative to a center line: `s` is the distance along it, `t` is the lateral offset, positive to the left. They are only meaningful together with the **Lanelet** or the **Lane path** they refer to.
_Avoid_: Frenet coordinates without saying which line they refer to

**Trajectory**:
The position, heading, speed and acceleration of a vehicle at each time step of the scenario.
_Avoid_: Path, trace

**Inverse driving direction**:
The vehicle moves against the direction of its **Lanelets**, e.g. oncoming traffic. Left and right still refer to the direction of the **Lanelets**.
_Avoid_: Backwards (which suggests a vehicle in reverse gear)

### Lane changes

**Lane change**:
The movement of a vehicle from its **Lane** to the center line of a neighboring **Lane**.

**Polynomial lane change**:
A **Lane change** of a given duration with a smooth lateral movement. The vehicle points in the direction of its movement.

**vy lane change**:
A **Lane change** with a constant lateral speed `vy`. The vehicle keeps pointing in the direction of the **Lane**, i.e. it does not yaw.
_Avoid_: Linear lane change
