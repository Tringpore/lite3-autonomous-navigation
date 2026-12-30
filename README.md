# Lite3 Autonomous Obstacle Course

Software that gets a DEEP Robotics Lite3 robot dog through an obstacle course it has never seen, with no driver.

![The Lite3 crossing the block field](docs/readme/robot-on-course.jpg)

Built for the **TL@SUTD Robotics Innovation Challenge 2026** by a team of four, as part of SUTD's 30.119 Intelligent Robotics course. The course is a maze of 1 m tiles with ramps, blocks, a slotted ladder, curtains and stairs. The robot maps it as it goes, chooses its own route, and photographs rooms to find survivors, hazard signs and QR codes.

**Best Innovation Award, and 1st in the preliminaries**, together with our [vision-guided paper plane](https://github.com/Tringpore/vision-guided-paper-plane).

## Watch a full run

[![Full practice run on YouTube](docs/readme/video-run.jpg)](https://youtu.be/ZIvwhBCMfYw)

A full practice run, with the live RViz map and the robot's own photos in the corners.

## The course

| Blocks, ramps, slotted ladder and stairs | A room with a mock shop inside |
|---|---|
| ![The sample course from above](docs/readme/course-overview.jpg) | ![A room on the sample course](docs/readme/course-room.jpg) |

The layout changes and isn't known in advance, so nothing can be hard-coded.

The robot also carries the launcher for our paper plane, the other half of the challenge:

<p align="center"><img src="docs/readme/robot-with-plane.jpg" alt="The team with the Lite3 carrying the paper plane and its launcher" width="560"></p>

## How it works

```mermaid
flowchart LR
    subgraph IN["Sensors"]
        LID["Lidar + IMU"]
        DEP["Depth camera"]
        RGB["Color camera"]
    end
    subgraph MAP["Mapping"]
        FL["FAST-LIO<br/>odometry"]
        EM["Height map<br/>4 cm cells"]
        CLS["Terrain classes<br/>flat, uneven, obstacle"]
        SD["Step detector"]
        TM["Tile map<br/>1 m tiles and walls"]
    end
    subgraph DO["Deciding and moving"]
        PL["A* planner"]
        EX["Tile executor"]
        RT["Walk, turn, cross<br/>rough ground, climb"]
    end
    subgraph SEE["Vision"]
        CUR["Curtain detector<br/>YOLO11n-seg"]
        ROOM["Room photos<br/>vision-language model"]
        QR["QR codes<br/>OpenCV"]
    end
    LID --> FL --> EM
    LID --> EM
    DEP --> EM
    EM --> CLS --> TM
    EM --> SD --> EX
    TM --> PL --> EX --> RT
    RGB --> CUR --> TM
    RGB --> ROOM --> REP["Findings report"]
    RGB --> QR --> REP
```

### Mapping

FAST-LIO combines the lidar and IMU to track where the robot is. The lidar and depth camera then build a height map with 4 cm cells, which is used to find rough ground, walls and steps.

| Height map of the course | The stairs, as the robot sees them |
|---|---|
| ![Height map in RViz](docs/readme/height-map.jpg) | ![Stairs in RViz](docs/readme/stairs-rviz.jpg) |

### Route planning

The height map is reduced to a grid of 1 m tiles. Each tile is flat, uneven, blocked or unknown, and each edge is a wall or open. An A* planner searches over the robot's tile and heading, and plans again after every step as the map grows. Turning on rough ground costs more than turning on flat ground, because the robot's feet can slip into the ladder's slots.

![Tile map and route in RViz](docs/readme/route-map.jpg)

*The robot's path (blue) over the tile map from one practice run. Red edges are walls and green edges are open.*

### Rough ground and stairs

Each type of ground has its own routine, and a single executor runs one at a time. The stair routine is a ROS 2 action: it finds the steps in the height map, lines the robot up, climbs, and checks that it has landed.

![The Lite3 climbing the stairs](docs/readme/stairs.jpg)

### Vision

To the lidar, a curtain looks like a wall. A YOLO11n segmentation model finds curtains in the camera picture and the depth camera measures how far away they are, so the planner knows it can push through. In each room, the robot takes photos and sends them to a vision-language model (OpenAI's GPT-6.1 Terra), which reports what kind of room it is and what is in it.

![Curtain detection](docs/readme/curtain.jpg)

## Results

| | |
|---|---|
| Competition | Best Innovation Award, 1st in the preliminaries |
| Best practice score | 45 out of 50 |
| Stair climbs | 31 of 37 logged climbs reached the landing, in about 5 seconds each |
| Tests | More than 1,300 automated tests, plus simulated courses with random layouts |

In the finals, a technical fault meant the robot couldn't finish the course. The same software ran it cleanly a few minutes later.

## What's in this repo

The ROS 2 packages are in [`korea_gt/src`](korea_gt/src):

| Package | What it does |
|---|---|
| [`korea_gt_bringup`](korea_gt/src/korea_gt_bringup) | Launch files for the mapping stack |
| [`lite3_elevation_mapper`](korea_gt/src/lite3_elevation_mapper) | Height map from the lidar and depth camera |
| [`lite3_step_detector`](korea_gt/src/lite3_step_detector) | Finds steps, drops and walls in the height map |
| [`lite3_uneven_terrain`](korea_gt/src/lite3_uneven_terrain) | Classifies the ground and crosses rough modules |
| [`lite3_tiles`](korea_gt/src/lite3_tiles) | Tile map, A* planner, executor, curtain detector and simulated courses |
| [`lite3_climb`](korea_gt/src/lite3_climb) | Stair climbing and descent, with an action server |
| [`lite3_course`](korea_gt/src/lite3_course) | Room photos, QR codes and task reports |
| [`lite3_bt`](korea_gt/src/lite3_bt) | Behavior tree that runs the mission |
| [`lite3_interfaces`](korea_gt/src/lite3_interfaces) | Shared ROS 2 messages and actions |

## Try it without the robot

The planner and routines are plain Python, so their tests run on a laptop:

```bash
git clone https://github.com/Tringpore/lite3-autonomous-navigation.git
cd lite3-autonomous-navigation/korea_gt/src/lite3_tiles
python3 -m pip install numpy pytest
python3 -m pytest -q test/test_planner.py test/test_tiles.py test/test_steps.py test/test_routines.py
```

The full test suite needs ROS 2. To try whole courses, [`tools/sim_random.py`](korea_gt/src/lite3_tiles/tools/sim_random.py) generates random layouts and runs the robot through them in simulation.

## Running on the robot

The robot runs ROS 2 Humble, and the laptop runs Jazzy for RViz and recording. You need a Lite3 with its lidar and depth camera, and someone ready at the emergency stop.

| Guide | What it covers |
|---|---|
| [Run scripts](korea_gt/src/lite3_tiles/tools/run/README.md) | Checks, then starts a full run |
| [OPERATIONS.md](OPERATIONS.md) | Lab setup and running the stairs on their own |
| [README_tiles.md](README_tiles.md) | How the tile navigation was designed, and why |

This is a cleaned-up copy of our private team repo. The lab notes and commit history are left out, so some docs and code comments mention files that are not here. Network addresses and hostnames are placeholders.

## Team

![The team with the Best Innovation Award](docs/readme/team.jpg)

*The robot dog and paper plane teams with the Best Innovation Award.*

| | Main areas |
|---|---|
| **JJ** | Stair climbing, height mapping, A* path planning, system integration and testing |
| **Mark** | Rough ground |
| **Ariel** | Navigation |
| **Haikal** | Computer vision |

The Lite3 is made by DEEP Robotics. FAST-LIO and the drivers on the robot were provided with the course.
