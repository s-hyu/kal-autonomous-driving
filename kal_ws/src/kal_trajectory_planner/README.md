# KAL Trajectory Planner

Core library implementation of the trajectory planner for the Kognitive Automobile Lab stack.

## How it works

The planner consumes the BEV scene, current ego pose, and planner configuration.
It selects the active reference path with a finite-state machine for lane following, obstacle passing, return to the right lane, and cone-corridor stopping.
Output trajectories are sampled from the current ego pose along the selected map-frame reference path.

## Usage

Call `TrajectoryPlanner::plan(...)` from the ROS wrapper.
The legacy standalone demo-style `computeTrajectory` API has been removed.
