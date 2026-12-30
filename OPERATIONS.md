# 30.119 Lite3 Challenge

Autonomous obstacle course on a DEEP Robotics Lite3: map the ground ahead, find steps, climb the
stairs and come down the far side.

## How the pieces connect

The robot's drivers live in the robot's ROS domain (63). Our code runs on the robot-pc container
(ROS 2 Humble, domain 6). The course domain bridge copies topics between the two, only once
someone on the other side subscribes or publishes. The laptop (Jazzy, domain 6) watches and records.

```mermaid
flowchart LR
    subgraph ROBOT["Robot + course drivers (domain 63)"]
        SENS["Lidar, IMU, depth camera,<br/>leg joints"]
        CTRL["Motion controller"]
    end

    BR{{"Course domain bridge<br/>63 ⇄ 6"}}

    subgraph G6["robot-pc container (domain 6, Humble)"]
        FL["FAST-LIO<br/>(lite3_launcher)"]
        MAP["lite3_elevation_mapper<br/>2.5D height map, 4 cm cells"]
        DET["lite3_step_detector<br/>steps, drops, side frames"]
        CLIMB["climb_routine<br/>(lite3_climb)"]
        DOWN["descend_routine<br/>(lite3_climb)"]
        PRE["preflight<br/>(checks only)"]
    end

    LAP["Laptop (Jazzy)<br/>RViz, bags, replays"]

    SENS --> BR
    BR -- "/livox/points, /livox/imu" --> FL
    BR -- "/camera/depth/image_raw<br/>/livox/points" --> MAP
    FL -- "/odom + TF odom→base_link" --> MAP
    MAP -- "/elevation_mapper/elevation_map" --> DET
    DET -- "/step_detector/detection" --> CLIMB
    DET -- "/step_detector/detection" --> DOWN
    FL -- "/odom" --> CLIMB
    BR -- "/imu/data (pitch, roll)" --> CLIMB
    BR -- "/imu/data" --> DOWN
    CLIMB -- "/cmd_vel speed<br/>/simple_cmd modes, H-Step" --> BR
    DOWN -- "/cmd_vel speed" --> BR
    BR --> CTRL
    G6 -.-> LAP
    DET -.-> PRE

    classDef robot fill:#c0392b,stroke:#922b21,color:#fff
    classDef ours fill:#2e86c1,stroke:#1b4f72,color:#fff
    classDef course fill:#7f8c8d,stroke:#566573,color:#fff
    class SENS,CTRL robot
    class MAP,DET,CLIMB,DOWN,PRE ours
    class FL,BR,LAP course
```

Red = robot, blue = our packages, grey = course-provided or tools.

- `ros2 launch korea_gt_bringup stack.launch.py` starts FAST-LIO, then (after 5 s) the mapper and
  detector. Start it with the robot standing still on level floor.
- The routines take the **step detector's** view at the start of a move and remember the riser as a
  spot in the odom frame. From close up the camera can't see the step (HIDDEN within ~0.7 m),
  so during the climb they compare FAST-LIO's position with that spot instead.
- The climb stops on top when the body is level, when it levels out after the climb, or at 0.50 m
  past the first riser. Because FAST-LIO can stall on the stairs, that distance is the larger of
  FAST-LIO's and a backup worked out from the commanded speed. The backup on its own only stops
  the climb once pitch is below 20°.
- Going down, FAST-LIO is unreliable, so the descent is judged by body tilt from `/imu/data`. Its
  go/no-go comes from the detector while the robot stands level on top: a hidden drop of 18–48 cm
  at the feet, with lower ground within 0.85 m. It never tilts nose-down to look (on 29 Oct that
  showed no steps, so it was removed).
- On top, `--descend` waits only 0.5 s after the climb (`--top-settle`) before the descent's own
  2 s level check, about 3.5 s standing still in all. On 29 Oct it was 6.3 s (3 s + 2 s + the 1 s stop).
- **The course bridge is the weak point.** Heavy subscribers (bags with `/livox/points` or the
  depth image) drop `/livox/imu` from about 200 Hz to 30–100 Hz, and FAST-LIO then loses track on the
  stairs. Record light bags, and only start a run if preflight shows the IMU at 120 Hz or more.

## The climbing and descent routines

```mermaid
stateDiagram-v2
    direction LR
    state "Climb (climb_routine)" as UP {
        SNAPSHOT: SNAPSHOT<br/>look once, check it is a stair
        APPROACH: APPROACH<br/>walk or back up to 1.0 m
        TURN: TURN<br/>square up (--align)
        CENTRE: CENTRE<br/>sidestep to the stairs' middle
        CLIMB: CLIMB<br/>walk on, by pitch + odom
        BACK_OFF: BACK_OFF 20 cm
        RETRY: RETRY (max 2)
        [*] --> SNAPSHOT
        SNAPSHOT --> APPROACH: 1.2–2.0 m or 0.6–0.8 m
        APPROACH --> SNAPSHOT: new look
        SNAPSHOT --> TURN: --align
        TURN --> CENTRE
        SNAPSHOT --> CLIMB
        CENTRE --> CLIMB
        CLIMB --> BACK_OFF: not committed, slipped or stuck
        BACK_OFF --> CENTRE
        CENTRE --> RETRY
        RETRY --> CLIMB
        CLIMB --> DONE_UP: level on top / levelled off / 0.50 m past riser
        CLIMB --> ABORTED_UP: 10 s on the stairs
        SNAPSHOT --> GAVE_UP: nothing / not a stair / too close
        RETRY --> GAVE_UP: 2 retries used
        DONE_UP: DONE
        GAVE_UP: GAVE_UP (still on the floor)
        ABORTED_UP: ABORTED → manual mode
    }
    state "Descent (descend_routine, or climb_routine --descend)" as DN {
        SETTLE: SETTLE<br/>level for 2 s, keep the detector's views
        SNAP_DOWN: SNAPSHOT_DOWN<br/>drop of 18–48 cm at the feet,<br/>lower ground within 0.85 m
        DESCEND: DESCEND<br/>forwards, by pitch
        [*] --> SETTLE
        SETTLE --> SNAP_DOWN
        SNAP_DOWN --> DESCEND
        SNAP_DOWN --> CHECK_ONLY: --check-only
        DESCEND --> DONE_DN: level again for 1 s + 1 s
        SNAP_DOWN --> GAVE_UP_DN: no drop seen (or FAST-LIO lost)
        DESCEND --> ABORTED: pitch < -50°, roll > 20°, > 25 s
        CHECK_ONLY: DONE (no walking)
        DONE_DN: DONE
        GAVE_UP_DN: GAVE_UP (still on top)
        ABORTED: ABORTED → manual mode
    }
    UP --> DN: after DONE, with --descend
```

Any time, on either routine: Enter, Ctrl-C, too much tilt or roll, or a silent IMU or odom
stops the robot and switches it to manual mode.

## Repository layout

```
├── korea_gt/                   ROS 2 workspace → ~/korea_gt on robot-pc and the laptop
│   └── src/
│       ├── korea_gt_bringup/       stack.launch.py (FAST-LIO + mapper + detector + depth relay)
│       ├── lite3_elevation_mapper/ 2.5D height map from depth image + lidar
│       ├── lite3_step_detector/    steps, drops, walls, side frames from the map
│       ├── lite3_climb/            climb_routine, descend_routine, preflight, climb_test,
│       │                           climb_action_server, scripts/full_run.sh; test/ has the
│       │                           laptop checks and bag replays
│       ├── lite3_interfaces/       ClimbStairs action, StairsStatus message
│       └── lite3_bt/               behaviour tree runner (BehaviorTree.CPP v4, Groot2 on port 1667)
├── laptop_tools/ti_ws/         laptop copy of transfer_interfaces (for /simple_cmd); never copy to robot-pc
└── photos/                     terrain
```

## Lab session: start-up to a full run

**1. Laptop: connect.** `ping` should answer. If it doesn't, bring the wired profile up.
```bash
ping -c 3 192.0.2.76
nmcli connection up lite3-wired
```

**2. Laptop: copy the latest code to robot-pc** (only after code changes):
```bash
scp -r ~/korea_gt/src/lite3_climb ~/korea_gt/src/lite3_step_detector ~/korea_gt/src/korea_gt_bringup ~/korea_gt/src/lite3_interfaces ~/korea_gt/src/lite3_bt robot:~/korea_gt/src/
```

**3. robot-pc: 4 terminals** (`ssh robot`). Source in each one:
```bash
source ~/ros2_ws/install/setup.bash && source ~/lite3_ws/install/setup.bash && source ~/korea_gt/install/setup.bash
```
T1 = stack, T2 = commands, T3 = emergency stop, T4 = spare (the tree runner, if you use it).

**4. T2: rebuild** (after a copy) **and check the IMU rate.** It should be about 150–200 Hz; at about 30 Hz, power cycle the robot.
```bash
cd ~/korea_gt && colcon build --symlink-install --packages-select lite3_interfaces lite3_climb lite3_step_detector korea_gt_bringup lite3_bt && source install/setup.bash
ros2 topic hz /livox/imu
```

**5. T1: stack.** The robot must be standing still and level on the floor, about 1 m from the first step.
The depth relay is on by default (it reads the depth camera straight from the robot's domain 63, so
the course bridge doesn't slow the IMU down); `depth_relay:=false` is the old way.
```bash
ros2 launch korea_gt_bringup stack.launch.py
```

**6. T2: preflight**, about 10 s later. Every line should be `ok`: the IMU needs 120 Hz or more, and
the "sees" line should read `up ~13 cm at ~1.0 m`. Also check there's enough disk space.
```bash
ros2 run lite3_climb preflight
df -h ~
```

**7. Ready.** T2: `lite3_auto`. T3: type `lite3_manual` but **don't press Enter**; it's the emergency
stop. Have a spotter beside the stairs, and keep the battery above 50%.

**8. T2: full run** (climb, then straight on down), either **(a)** from the terminal or **(b)**
through the behaviour tree. Both record a light bag of the run automatically (`~/<label>`; no
`/livox/points` or depth image, they slow the bridge) and close it properly when the run ends,
Enter or Ctrl-C included.

**(a) Terminal.** The speeds and `--drop-min` live at the top of `full_run.sh`. Type `go`. After
`committed`, only press Enter (or Ctrl-C) if the robot is clearly falling.
```bash
bash ~/korea_gt/src/lite3_climb/scripts/full_run.sh full_N
```
Extra flags go after the label and win (`full_run.sh full_N --top-speed 0.15`); `BAG=0` in front
skips the bag. To run the stages on their own:
```bash
ros2 run lite3_climb climb_routine --speed 0.15 --step-speed 0.25 --top-speed 0.10 --align --label v3_N
ros2 run lite3_climb descend_routine --check-only --label check_N
ros2 run lite3_climb descend_routine --down-speed 0.10 --drop-min 0.06 --label down_N
```

**(b) Behaviour tree, watched in Groot2.** Same routine and safety stops, no `go` prompt: the tree
starts the climb once it has seen the stairs 3 times. Needs `ros-humble-behaviortree-cpp` in the
robot-pc container (installed 4 Nov). Each goal is recorded as `~/bt_<date>_<time>`.
```bash
ros2 run lite3_climb climb_action_server                                  # T2
ros2 run lite3_bt bt_runner --ros-args -p dry_run:=true                   # T4: first a dry run (nothing moves)
ros2 run lite3_bt bt_runner                                               # T4: the real run
```
Laptop: `~/Groot2/bin/groot2` → **Monitor** → `192.0.2.76` (Wi-Fi: `198.51.100.76`), port `1667`
→ **Connect**. Boxes turn yellow (running), green (success) or red (failure). **Ctrl-C on
`bt_runner` cancels the climb** (stop + manual mode); `lite3_manual` in T3 stays the emergency stop.
The tree, its boxes and how to edit it: `korea_gt/src/lite3_bt/README.md`.

**9. Afterwards.** Press Enter in T3 (manual mode).
- **The descent refused on top** (`no staircase down seen`, usually because FAST-LIO was lost): with
  the robot still on top, restart the stack (step 5), then run `descend_routine --down-speed 0.10 --drop-min 0.06`.
- **Before the next climb:** restart the stack with the robot on the floor (step 5).

**10. Laptop: copy the bags and logs.** Check they arrived, then delete them on robot-pc (`rm -rf ~/full_N`).
```bash
scp -r robot:~/full_N ~/bags/
scp robot:~/climb_tests/$(date +%Y%m%d)_* ~/bags/climb_tests/
```

**Shutting down:** Ctrl-C everything, sit the robot (`lite3_manual`, then sit it with the remote), then
use the NUC button (not `sudo shutdown`), then power off the robot.

## Test on the laptop (no robot)

```bash
cd ~/korea_gt/src/lite3_climb/test
python3 routine_fake_check.py     # climb/descent cases against a pretend robot on the measured stairs (needs ti_ws sourced)
python3 descent_check.py          # descent logic on made-up stairs
python3 routine_replay.py --attempts ~/bags/routine_v2_*   # replay real runs
python3 action_fake_check.py      # the action server (domain 97)
python3 ../../lite3_bt/test/bt_fake_check.py   # pretend robot + action server + tree (domain 98)
```
Trying the tree by hand with Groot2 against the pretend robot: `korea_gt/src/lite3_bt/README.md`.
