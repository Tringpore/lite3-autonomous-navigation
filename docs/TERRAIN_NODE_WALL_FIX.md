# Terrain node: stepping off the ladder was refused as a "wall" (13 Nov)

For: whoever looks after `lite3_uneven_terrain`. This explains what went wrong on course 2,
what was changed in the copy pinned in the tiles branch (`tiles_test`), and what is still open.
Your own copy (`~/ws_terrain` on the robot) has **not** been touched.

## What happened

On course 2 the robot crosses the ladder `(1, 0)`, turns left on it, and then has to step off
the ladder's side onto module `(1, 1)`. In three runs on 13 Nov:

| Run | Step off the ladder | Terrain node log |
|---|---|---|
| L1b | walked off | no wall ahead |
| L4 | refused twice, edge closed | `[CROSSING] obstacle 0.00-0.18 m ahead of the front feet: no further forward` |
| L4g | refused three times, edge closed | `[CROSSING] obstacle 0.01 m ahead of the front feet: no further forward` |

The robot never got to the stairs in L4 / L4g. The robot can make this step (it did in L1b);
the terrain node's wall check said no.

## Why

`UnevenTerrainPipeline._wall_ahead` (`pipeline.py`) stops forward motion while crossing when
`crossing.wall_min_cells` (3) solid obstacle cells lie in the lane within
`crossing.wall_stop_distance` (0.40 m) of the front feet. A cell is solid when it is at least
`height_map.obstacle_min_height` (**0.25 m**) above the floor.

That limit is measured from the **floor**, the same on flat ground and on a module. On the
ladder the robot already stands ~0.12 m up. The front edge of module `(1, 1)` maps at up to
**0.26-0.30 m** above the floor (`region_max_h` in `/uneven_terrain_node/debug`; the module's
typical height, `region_h`, is ~0.15 m). So the edge counts as a wall, although from the feet it
is an ordinary step.

![The rule, side view](img/wall_rule.png)

Whether it triggered depended on luck: in L1b the robot's front feet were already on the edge
when the check ran; in L4 / L4g they stopped just short of it.

## Status (read this first)

**The fix below is switched off by default** (`crossing.wall_min_height: 0.25`, the same as
before). With it on (0.35 m), the step off the ladder is clear on the L4g maps, but in 50 random
simulated courses (stairs on each) the robot then also walked into 0.30 m blocks and stairs from a
module and tipped: **14 aborts** (`body pitch -36 to -41 deg (limit 35): tipping over`),
against 0 before. With 0.25 again, 8 of the 9 aborted explore courses finished cleanly. A fixed
height can't tell "the next module's edge, 0.26-0.30 m" from "a 0.30 m block or the stairs":
the course's stairs are ~0.30 m too. So the real fix needs something else (see "What I would
ask you to look at"). On the robot, the tile code's slow push-through (third try on the only
way on) is what gets past the ladder for now.

**Old bags agree.** All 50 old bags with elevation maps (ladder runs, the 11-13 Nov tile runs,
`stairs_01`; 15,506 maps), the pipeline run in order with its own floor estimate, the wall check
ahead of the robot at every second map: of 5,447 maps where something blocks at 0.25 m, 339 no
longer block at 0.35 m. Among them: **`stairs_01`**, the wall in front of the real stairs, 3 of
13 frames; **`ladder_5`**, the ladder's end wall (the bag where turning 0.2 m from it hit it),
3 frames. At 0.25 the result is the same as before the change on every map. (The sweep checks
every map, not only while crossing, so it overstates how often it would matter; but real walls
do read between 0.25 and 0.35 m.)

## What was changed (pinned copy only)

`lite3_uneven_terrain/params.py`, `CrossingParams`:

```python
# While crossing (the robot already on a module), a cell solid only for its height
# is a wall only from wall_min_height above the floor (height_map.obstacle_min_height,
# 0.25, still marks the obstacles elsewhere). ...
wall_min_height: float = 0.25   # 0.25 = off (as before); 0.35 = the rule below
```

`lite3_uneven_terrain/pipeline.py`, `_wall_ahead`: before counting the solid cells, drop the
ones whose height is between `obstacle_min_height` (0.25) and `wall_min_height` (0.35) above the
floor:

```python
solid = solid_obstacles(a)[x0:x1, y0:y1]
f = a.features
raw = None if f is None else (f.raw if f.raw is not None else f.elev)
if raw is not None:
    h = raw[x0:x1, y0:y1]
    with np.errstate(invalid='ignore'):
        low = ((h >= a.ground_ref + self.p.height_map.obstacle_min_height)
               & (h < a.ground_ref + c.wall_min_height))
    solid = solid & ~low
idx = np.argwhere(solid)
```

What it does **not** change:
- `_wall_ahead` only runs in `CROSSING` / `EXIT_CONFIRM`, so walking on the floor (FLAT,
  APPROACH) and the obstacle classes in the map are unchanged.
- Cells remembered from earlier maps (NaN height) and deep cells still count as walls.
- Course walls (mapped at 0.45-0.60 m) are above 0.35 m and still stop the robot.

**Tried first and dropped:** measuring from the height under the front feet instead of the
floor. On the ladder that height jumped between 0.0 and 0.43 m from frame to frame (rungs, gaps,
the next module's edge), and the body height from odometry read 5-18 cm *below* the floor in the
rugged gait. Neither is steady enough.

## Checked

- **Replay on the real maps** (each `/elevation_mapper/elevation_map` + `/odom` from the bags,
  through `_wall_ahead`, old vs new limit). Frames that would block (wall under 0.40 m):

  | Run | Old rule | New rule |
  |---|---|---|
  | L4g | 35 / 65 | **0 / 65** |
  | L4 | 51 / 70 | 13 / 70 |
  | L1b | 6 / 60 | 2 / 60 |

  ![Replay](img/wall_replay.png)

  In L4 a few cells in the lane map at 0.37-0.58 m (a leg in view, a post or the wall seen at
  an angle?); they still count, so L4 would still have been blocked part of the time.
- **New tests** in `test/test_robustness_units.py`:
  `test_crossing_the_next_modules_edge_is_a_step_not_a_wall` (a 0.28 m edge seen from a 0.12 m
  deck: no wall; with the old limit: a wall) and `test_crossing_a_real_wall_is_still_a_wall`
  (a 0.45 m wall is still one).
- The terrain node's full test suite: see "Test results" below.
- Files changed: `params.py`, `pipeline.py`, `config/uneven_terrain.yaml`,
  `test/test_robustness_units.py`.

## What I would ask you to look at

1. A fixed height does not work (simulator: the robot walks into 0.30 m blocks and stairs).
   The rule has to tell "a step onto the next module" from "a block": for example the cell's
   region's typical height (`region_h`, ~0.15 m for module (1, 1)) rather than its peak
   (`region_max_h`, 0.26-0.30 m), or a stairs / tall-block region (`live.stairs`, `too_high`)
   always counting as a wall.
2. A steadier "height under the feet" (for example from foot contacts or the body's height over
   a longer window) would allow a rule relative to the feet, which is what we actually want.
3. The cells at 0.37-0.58 m in front of the robot in L4: what are they?

## Related changes on the tiles side (for context)

The tile executor (`lite3_tiles`) also got a workaround: when the only way on has been refused
twice, the third try pushes through slowly (at most 0.40 m at 0.08 m/s, terrain node in
pass-through, stops if the body tilts over 25 deg). With the fix above it should rarely be
needed.

## Test results

- `lite3_uneven_terrain` (laptop, 13 Nov): **304 passed**, 1 skipped, 2 failed. The two failures
  are code-style checks on files not touched here (`alignment.py:285` C408,
  `tools/turn_test_planner.py:160` docstring); they were failing before.
- `config/uneven_terrain.yaml` has the new key `crossing.wall_min_height` (now `0.25`, i.e. off;
  it was `0.35` for the first test)
  (`test_yaml_keys_match_params_exactly` checks the YAML and the params match).
- `lite3_tiles` (uses the terrain node in-process): 166 passed, 3 skipped.
- Not yet run on the robot.

## Merging with `terrain_tuning` (14 Nov)

A trial merge of your `terrain_tuning` into `tiles_test` (local only, not pushed) has one
conflict, in `_wall_ahead`: your version returns `(distance, lateral)` for sideways travel, ours
adds the `wall_min_height` filter. Both fit together: the filter runs first (only when
`wall_min_height` is above `obstacle_min_height`, so it does nothing at the default), then your
sideways logic. Terrain node tests on the merge: 589 passed, the same 2 style checks failing.
Simulator and plan: `docs/PLAN_merge_terrain_tuning.md`. In short: with `side_mode: off` and
`dodge_max: 0` the merge does as well as our branch on 200 simulated courses. With the
step-round on, our tile code backs the robot into walls after it (our side to fix, if we want
it); with the sideways crossing on, the simulated robot often rolled past 30 deg crossing
sideways, so we would like to see it on the robot first.
