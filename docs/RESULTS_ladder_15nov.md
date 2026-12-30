# Ladder detection and the ladder cases: what was built and how it was tested (15 Nov)

Branch `ladder_detect` (off `unified`, local). Nothing of it has run on the robot yet: the lab
runs are in `LAB_ladder.md`. Plan and case table: `PLAN_ladder.md`.

## 1. What is in it

| Part | Where | Default |
|---|---|---|
| Identifier: ladder (and which way its slots run) / blocks / ramps / flat from a tile's height patch | `lite3_tiles/module_kind.py` (`classify`, `KindVotes`, `ModuleMap`) | - |
| Run on every terrain-node height map, `[KIND]` lines, labels on `/tiles/markers`, `TileMap.modules` | `tile_executor_node.py` | `ladder_detect:=false` |
| SideCross only onto an identified ladder met as an allowed case (C across the slots, D along) | `executor.py` `_side_case`, `planner.py` `side_case_ok` | `side_cases:=C` (with ladder_detect) |
| Wait up to 3 s on the flat tile for a module's kind before deciding | `executor.py` (`SideParams.kind_wait_s`) | with ladder_detect + side_cross |
| Explore looks past an identified ladder right ahead (it walked onto it and turned there); a look from a module ends with SideCross | `mission.py` `_past_module`, `executor.py` | with side_cross |
| Bag tools: mosaics, replay, labels, scoring | `tools/bag_mosaic.py`, `module_replay.py`, `module_labels.json`, `module_eval.py` | - |
| Simulator: the case table | `tools/sim_ladder_cases.py`; `LITE3_LADDER_DETECT`, `LITE3_SIDE_CASES` in the others | - |

With `ladder_detect` off nothing changes (the default tests and random courses below).

## 2. The modules, from the bags

87 bags have the height map (`ladder_*`, `turn_ladder_*`, `tiles_T*`, `tiles_L*`, ...). Mosaics
and patches showed three layouts: course 2 (6-14 Nov: ladder (1, 0) with its slots **across**
the way in, blocks (1, 1)), the 11-12 Nov course (T6-T9: ladder (1, 0) with its slots **along**
the way in, the ramps tile (1, -1), the sample course's crossed wedges = the slope tile), and
T9b-d (started elsewhere: ladder (0, 1), ramps (1, 1)). The oldest bags (`full_*`, `wedge_*`,
course 1's wedge box, October) have no height map (depth images only): not used.

What tells them apart on the robot's maps (4 cm cells, smoothed by the mapper):

| | ladder | blocks | ramps | flat |
|---|---|---|---|---|
| mean neighbour step across / along (ratio), p5-p95 | 2.9-10.4 | 1.0-1.3 | 1.0-1.3 | 1.1-1.6 |
| profile across the slots, detrended std | 1.6-4.7 cm | - | - | - |
| quarter planes | bumpy | 2-4 bumpy | 1-3 sloping 0.24-0.27 (15 deg) | level |

The ladder's height relative to the floor is **not** usable: its top reads above or level with
the floor depending on which level the map took for the floor.

## 3. Bag replay (every map, as the robot would; `tools/module_eval.py`)

Labels by hand per layout (`module_labels.json`, 64 bags labelled). 132 180 tile verdicts.

| True tile | ladder | blocks | ramps | flat | unsure |
|---|---|---|---|---|---|
| ladder (23 880) | **90.6 %** | 0.1 % | 0 | 0 | 9.3 % |
| blocks (18 681) | **0** | 63.6 % | 0.7 % | 0 | 35.7 % |
| ramps (4 229) | **0** | 1.5 % | 78.9 % | 0 | 19.6 % |
| flat (2 582) | **0** | 5.6 % | 0 | 67.5 % | 26.8 % |

- Slot direction: **0** ladder verdicts with the wrong slots (both orientations in the bags).
- 'ladder' on a tile that is not one: **6** of 132 180 (3 tiles: the stairs with lost odometry in
  L5b, an unlabelled tile in T9b, course 2's dead end once in L4y); none became a tile's kind.
- With the vote (last 10, >= 5 and 70 %): **64 / 64** ladder tiles had the right kind and slots
  when the robot stepped on them (or at the bag's end); known a median 0.4 s after the first good
  view (p90 4.2 s, max 13.6 s), and at least 12 s before the robot stepped on (median 27 s).
  Wrong kinds when stepped on: 3, all blocks <-> ramps (no effect on the crossing).
- Thresholds +-30 % one at a time: ladder recall 79-93 %, 'ladder' on other tiles 1-22 (61 with
  the step ratio at 1.54): the defaults sit in the middle of wide margins.

Found along the way: course 2's ladder from the dead end (L4l) is seen 2 tiles away past the
blocks; the first, half-hidden views read 'blocks' (why the vote is a sliding majority, not a
lock).

## 4. Simulator

**Case table** (`sim_ladder_cases.py`: start, one module, the goal straight / left / right;
ladder across, ladder along, blocks, wedges; side_cross off / on / ladder_detect C / CD; 3
seeds): **144 / 144** as the table says, no wall contact. Sideways: ~24 s; the turn on the
module: 36-42 s. Every module identified correctly (ladder slots right).

**Course-2 replica** (`sim_course2.py`, seeds 1-2, with / without a 0.56 m doorway):

| | goal | explore |
|---|---|---|
| off | turn on the ladder, 80 s | turn on the ladder, 86 s |
| side_cross | SIDE, 73 s | **SIDE** after `look past it`, 85 s, no turn on the ladder (was: the turn) |
| ladder_detect C | SIDE (case C), 73 s | **SIDE (case C)** after `look past it`, 86 s, no turn on the ladder |

(Doorway: 75-76 contact ticks with SideCross, the rigid box against the post, as on `unified`;
the robot went through it in L5f-L5i.)

**Random courses** (100 seeds, stairs, explore + goal; 50 seeds without stairs; 50 with start
errors): section 6.

## 5. Tests

`lite3_tiles`: 238 passed, 3 skipped (flake8 / pep257 clean). New: `test_module_kind.py` (24:
synthetic ladder both ways, blocks, ramps, flat, the stairs, half-seen and walled patches, 16
patches cut from the bags, ladder cases, votes, ModuleMap on a turned grid), planner and
executor case gating, the kind wait, explore past a ladder, and the ROS node in process with
`ladder_detect:=true side_cross:=true` (arrives, `[KIND]` lines, no SideCross straight on).

## 6. Random courses and the start-error case table

**Case table with start errors** (`sim_ladder_cases.py --seeds 4 5 6 7 8 --start-error 0.15 8`:
start up to 15 cm / 8 deg off the centre): **236 / 240** as the table says. The 4 misses are
all the wedges module with `ladder_detect` on (seeds 7, 8): the tile stayed unidentified
(kind None, not 'ramps'); the robot did the safe thing (no SIDE, CROSS, turn on it), arrived, no
contact. Every SIDE that should happen happened; none that shouldn't.

**Random courses** (`sim_random.py`, 5 x 4 tiles, modules ladder / ladder_along / blocks /
wedges / random; `ok` = arrived (goal) or explored >= 95 % (explore) **and no wall contact**):

| Set | Setting | explore ok | goal ok | reached (any contact) explore / goal | runs with contact explore / goal | runs with a SIDE |
|---|---|---|---|---|---|---|
| 100 seeds, stairs | off (= `unified`) | 74 | 76 | 83 / 84 | 11 / 8 | 0 |
| | side_cross (any module) | 34 | 47 | 82 / 83 | 59 / 43 | 86 / 83 |
| | ladder_detect, C | 62 | 70 | 83 / 82 | 26 / 17 | 36 / 23 |
| | ladder_detect, CD | 50 | 66 | 86 / 84 | 42 / 22 | 59 / 47 |
| 50 seeds, no stairs | off | 43 | 46 | 46 / 49 | 3 / 3 | 0 |
| | ladder_detect, C | 32 | 41 | 46 / 48 | 14 / 9 | 24 / 13 |
| | ladder_detect, C, `side_min_gap 0.6` | **40** | **46** | 46 / 49 | 6 / 4 | 15 / 8 |
| | side_cross, `side_min_gap 0.6` | 34 | 46 | 47 / 50 | 13 / 4 | 43 / 28 |
| 50 seeds, stairs, start error 15 cm / 8 deg | off | 28 | - | 38 | 11 | 0 |
| | ladder_detect, C | 27 | - | 40 | 16 | 18 |

- `off` matches the night's `unified` numbers (74 / 76): with `ladder_detect` off nothing changed.
- **Reaching the goal / finishing the exploration is the same in every setting** (82-86 of 100).
  Nothing aborted. The drop in `ok` is wall contact only.
- **Where the extra contact comes from:** traced in 10 runs. Every extra contact is the sidestep
  (SIDE, rugged hold, 3.6-6 s) **through a 0.56 m doorway**: the simulator's robot is a rigid
  0.61 m box, and sideways that is wider than the doorway. It is the same contact as the course-2
  replica's doorway (section 4). The real robot went through course 2's doorway sideways in
  L5f-L5i. With `side_min_gap 0.6` (no sidestep through a doorway) the extra contact goes away:
  C matches off on goal (46 / 46) and is 40 vs 43 on explore. Those 3 runs brush a doorway on a
  plain CROSS / WALK, because the route after the SIDE went another way. None of the contact
  ticks are in a SIDE.
- Identifying the ladder only (C) instead of any module (side_cross) cuts the SIDEs from 86 to 36
  of 100 explore runs. The blocks, ramps and the random modules keep the forward crossing.
- With CD, 47 runs used case D (sidestep along the slots). The rigid box can't show the one risk
  of D, a foot staying in a slot, so `side_cases` stays `C` until LAB_ladder K5.
- **Identification on the random courses** (the simulator's ideal height map; the final kind
  of every module tile at the end of each run, all 7 detect sets, 4 235 module tiles over the
  runs):

| True module | right | wrong | not identified |
|---|---|---|---|
| ladder (both orientations) | 1 506 | **0** (no wrong kind, no wrong slot direction) | 170 |
| blocks | 701 | 0 | 80 |
| ramps (wedges) | 715 | 28 (as blocks) | 119 |
| random (made-up terrain) | blocks 596, ramps 17, flat 2 | **ladder 77** | 224 |

  The 'ladder' calls on random modules come from 15 modules (of 139 random modules in the 100
  courses), and every one of them has trenches (a random-module primitive: parallel slots 8-18 cm
  wide, up to 10 cm deep, any direction; 63 of the 139 have them). That shape is a ladder as far
  as the height map goes. The course's three real modules never read as one. On such a module
  the robot would sidestep across the trenches as on a ladder.

**For the lab:** keep `side_min_gap` at 0 on course 2 (the robot did go through its doorway
sideways). On a course with doorways the robot hasn't been through sideways, `side_min_gap:=0.6`
keeps the sidestep out of them; the robot then crosses forward and turns on the ladder (case E).

## 7. Open

1. Case D (sidestep along the slots) has never run on the robot: the simulator's rigid box
   can't show a foot dropping into a slot. `side_cases` stays `C` until LAB_ladder K5.
2. Case B (straight along the slots) is the plain CROSS, untested on the robot either way.
3. Settled (15 Nov): the competition's ladder, blocks and slopes are the same modules as the
   lab's, so the thresholds measured on the bags hold. Only the layout (where each module sits,
   which way the ladder is turned) can change, and the identifier handles both ladder
   orientations.
4. The 3 s kind wait: in the bags the kind came within 4.2 s of a good view in 90 % of cases;
   a wrong early 'blocks' at the moment of the decision would mean case E (safe, slower).
