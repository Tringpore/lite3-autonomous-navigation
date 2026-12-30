"""Tile planner on hand-made tile maps."""

from lite3_tiles.planner import from_tile_map, frontier_goal, plan, PlanParams
from lite3_tiles.tiles import edge_key, EdgeInfo, TileGrid, TileInfo, TileMap

AHEAD, LEFT, BEHIND, RIGHT = 0, 1, 2, 3


def course(kinds, walls=(), seen_open=True):
    """
    Make kind / edge functions for a hand-made course.

    kinds {tile: kind}; walls: pairs of tiles with a wall between.

    Edges between two known tiles are open unless listed as walls; others are unknown.
    """
    wall_keys = {edge_key(a, b) for a, b in walls}

    def kind(t):
        return kinds.get(t, 'unknown')

    def edge(a, b):
        if edge_key(a, b) in wall_keys:
            return 'wall'
        if seen_open and a in kinds and b in kinds:
            return 'open'
        return 'unknown'
    return kind, edge, list(kinds)


def actions(pl):
    return [s.action for s in pl.steps]


def test_straight_corridor():
    k, e, known = course({(i, 0): 'flat' for i in range(4)})
    pl = plan(k, e, (0, 0), AHEAD, (3, 0), known=known)
    assert actions(pl) == ['forward'] * 3 and pl.cost == 3.0


def ladder_corner():
    """ladder_6 as tiles: start, the ladder corner (wall ahead and right), the course goes left."""
    kinds = {(0, 0): 'flat', (1, 0): 'uneven', (1, 1): 'uneven', (1, 2): 'uneven',
             (2, 0): 'blocked', (0, 1): 'blocked', (0, -1): 'blocked', (1, -1): 'blocked',
             (2, 1): 'blocked', (2, 2): 'blocked'}
    walls = [((1, 0), (2, 0)), ((1, 0), (1, -1)), ((0, 0), (0, 1)), ((0, 0), (0, -1)),
             ((0, 0), (-1, 0))]            # and behind the start (the robot came that way)
    return course(kinds, walls)


def test_turns_left_on_the_ladder():
    k, e, known = ladder_corner()
    pl = plan(k, e, (0, 0), AHEAD, (1, 2), known=known)
    assert actions(pl) == ['forward', 'left', 'forward', 'forward'], [str(s) for s in pl.steps]
    assert pl.steps[1].tile == (1, 0) and pl.steps[1].kind == 'uneven'


def test_no_way_through_walls():
    k, e, known = course({(0, 0): 'flat', (1, 0): 'flat'}, walls=[((0, 0), (1, 0))])
    p = PlanParams(margin=0)
    assert plan(k, e, (0, 0), AHEAD, (1, 0), known=known, p=p) is None


def test_walls_and_blocked_tiles_force_a_detour():
    kinds = {(i, j): 'flat' for i in range(3) for j in range(2)}
    kinds[(1, 0)] = 'blocked'
    k, e, known = course(kinds)
    pl = plan(k, e, (0, 0), AHEAD, (2, 0), known=known, p=PlanParams(margin=0))
    assert (1, 0) not in [s.tile for s in pl.steps]
    assert pl.turns() == 3          # left, right, right: the goal heading is free


def test_turns_on_flat_rather_than_on_a_module():
    """Turning with the feet in the ladder's slots swung the body 27 deg (ladder_6)."""
    kinds = {(0, 0): 'flat', (1, 0): 'uneven', (0, 1): 'flat', (1, 1): 'flat'}
    k, e, known = course(kinds)
    pl = plan(k, e, (0, 0), AHEAD, (1, 1), known=known, p=PlanParams(margin=0))
    assert all(s.kind == 'flat' for s in pl.steps), [str(s) for s in pl.steps]


def test_crosses_a_module_when_the_way_round_is_long():
    kinds = {(i, 0): 'flat' for i in range(4)}
    kinds[(1, 0)] = 'uneven'
    kinds.update({(i, 1): 'flat' for i in range(4)})
    k, e, known = course(kinds, walls=[((i, 0), (i, 1)) for i in range(1, 3)])
    pl = plan(k, e, (0, 0), AHEAD, (3, 0), known=known, p=PlanParams(margin=0))
    assert actions(pl) == ['forward'] * 3 and pl.steps[0].kind == 'uneven'


def test_goal_heading():
    k, e, known = course({(i, 0): 'flat' for i in range(3)})
    pl = plan(k, e, (0, 0), AHEAD, (2, 0), goal_heading=LEFT, known=known)
    assert actions(pl)[-1] == 'left' and pl.steps[-1].heading == LEFT


def test_unknown_tiles_are_allowed_but_cost_more():
    k, e, known = course({(0, 0): 'flat'})
    pl = plan(k, e, (0, 0), AHEAD, (2, 0), known=known)
    assert actions(pl) == ['forward', 'forward']
    assert pl.cost == 2 * (4.0 + 1.0)


def test_frontier_is_the_nearest_unseen_tile():
    k, e, known = ladder_corner()
    goal, pl = frontier_goal(k, e, (0, 0), AHEAD, known=known)
    assert goal == (1, 3)                       # past the end of the uneven run, to the left
    assert actions(pl)[-1] == 'forward' and pl.steps[-1].kind == 'unknown'


def test_frontier_none_when_all_seen_and_enclosed():
    kinds = {(0, 0): 'flat', (1, 0): 'flat'}
    walls = [((0, 0), (0, 1)), ((0, 0), (0, -1)), ((0, 0), (-1, 0)),
             ((1, 0), (1, 1)), ((1, 0), (1, -1)), ((1, 0), (2, 0))]
    k, e, known = course(kinds, walls)
    assert frontier_goal(k, e, (0, 0), AHEAD, known=known) is None


def test_frontier_beside_the_start_when_nothing_closes_it():
    """Unseen tiles beside the start (one turn) are cheaper than the end of the module."""
    k, e, known = course({(0, 0): 'flat', (1, 0): 'uneven'})
    goal, pl = frontier_goal(k, e, (0, 0), AHEAD, known=known)
    assert goal in ((0, 1), (0, -1)) and len(pl.steps) == 2 and pl.turns() == 1


def test_frontier_skips_tiles_given_up_on():
    k, e, known = ladder_corner()
    goal, _ = frontier_goal(k, e, (0, 0), AHEAD, known=known, skip={(1, 3)})
    assert goal != (1, 3)


def test_from_tile_map_counts_the_visited_start_tile_as_flat():
    tm = TileMap(TileGrid(0.0, 0.0, 0.0))
    tm.tiles[(0, 0)] = TileInfo(kind='unknown', visited=True)
    tm.tiles[(1, 0)] = TileInfo(kind='uneven')
    tm.edges[edge_key((0, 0), (1, 0))] = EdgeInfo(state='open')
    kind, edge = from_tile_map(tm)
    assert kind((0, 0)) == 'flat' and kind((1, 0)) == 'uneven' and kind((5, 5)) == 'unknown'
    assert edge((1, 0), (0, 0)) == 'open' and edge((0, 0), (0, 1)) == 'unknown'
    pl = plan(kind, edge, (0, 0), AHEAD, (1, 0), known=list(tm.tiles))
    assert actions(pl) == ['forward'] and pl.cost == 3.0


def test_no_turn_planned_on_a_module_the_node_would_carry_on_through():
    """Random course 36 (9 Nov): a turn on a module with the way on ahead open never happens."""
    kinds = {(0, 0): 'flat', (1, 0): 'uneven', (2, 0): 'flat', (1, 1): 'flat', (2, 1): 'flat',
             (0, 1): 'blocked'}
    k, e, known = course(kinds, walls=[((0, 0), (0, 1))])
    pl = plan(k, e, (0, 0), AHEAD, (1, 1), known=known, p=PlanParams(margin=0))
    assert all(not (s.kind == 'uneven' and s.action != 'forward') for s in pl.steps), \
        [str(s) for s in pl.steps]
    assert pl.steps[-1].tile == (1, 1)
    # standing on the module already: it may turn there
    pl = plan(k, e, (1, 0), AHEAD, (1, 1), known=known, p=PlanParams(margin=0))
    assert actions(pl) == ['left', 'forward']


def test_a_module_stop_turn_when_there_is_no_other_way():
    # 22 Nov sim_random35 seed 9: the start's way out (1, 0) is a module, the room (2, 0) ahead
    # of it, the course on to its left (1, 1). No turn on the module (the node carries the robot
    # through): (1, 1) was never reached, EXPLORED with half the course unseen.
    kinds = {(0, 0): 'flat', (1, 0): 'uneven', (2, 0): 'flat', (1, 1): 'flat'}
    k, e, known = course(kinds, walls=[((0, 0), (0, 1)), ((2, 0), (2, 1)), ((0, 1), (1, 1))])
    assert plan(k, e, (0, 0), AHEAD, (1, 1), known=known,
                p=PlanParams(margin=0, module_stop_cost=0.0)) is None
    pl = plan(k, e, (0, 0), AHEAD, (1, 1), known=known, p=PlanParams(margin=0))
    assert actions(pl) == ['forward', 'left', 'forward'], [str(s) for s in pl.steps]


def test_frontier_ahead_on_flat_before_looking_at_the_start_tiles_sides():
    """12 Nov, T9c: explore turned to look at the start tile's unseen side (a wall) first."""
    kinds = {(0, 0): 'flat', (1, 0): 'flat'}
    k, e, known = course(kinds, walls=[((1, 0), (2, 0)), ((1, 0), (1, -1))])
    goal, pl = frontier_goal(k, e, (0, 0), AHEAD, known=known)
    assert goal == (1, 1) and actions(pl)[0] == 'forward', (goal, actions(pl))


def test_stairs_only_straight_through_along_their_axis_either_way():
    tm = TileMap(TileGrid(0.0, 0.0, 0.0))
    for t in ((0, 0), (1, 0), (2, 0), (1, 1), (0, 1)):
        tm.tiles[t] = TileInfo(kind='flat')
    tm.set_stairs((1, 0), AHEAD)
    k, e = from_tile_map(tm)
    pl = plan(k, e, (0, 0), AHEAD, (2, 0), known=list(tm.tiles))
    assert [s.tile for s in pl.steps] == [(1, 0), (2, 0)] and pl.steps[0].kind == 'stairs'
    assert e((1, 0), (1, 1)) == 'wall', 'no stepping off the side of the stairs'
    # 21 Nov review (xsim x_stairs_deadend): the stairs go up and down the other side, the
    # same both ways: from the landing back over them to their foot, facing the way of travel
    back = plan(k, e, (2, 0), (AHEAD + 2) % 4, (0, 0), known=list(tm.tiles))
    assert [(s.action, s.tile, s.heading) for s in back.steps] == [
        ('forward', (1, 0), BEHIND), ('forward', (0, 0), BEHIND)], back.steps
    assert back.steps[0].kind == 'stairs'
    # ... and never onto them from the side
    side = plan(k, e, (1, 1), RIGHT, (1, 0), known=list(tm.tiles))
    assert side is None or all(s.tile != (1, 0) or s.heading % 2 == AHEAD % 2
                               for s in side.steps), side


def test_both_ends_of_the_stairs_are_landings():
    # the far end of the stairs (the foot, seen from the landing side) often reads blocked
    # from afar: unseen until the robot is there, as the landing beyond them was already
    tm = TileMap(TileGrid(0.0, 0.0, 0.0))
    tm.tiles[(2, 0)] = TileInfo(kind='flat', visited=True)
    tm.tiles[(1, 0)] = TileInfo(kind='uneven')
    tm.tiles[(0, 0)] = TileInfo(kind='blocked')
    tm.set_stairs((1, 0), AHEAD)
    k, _ = from_tile_map(tm)
    assert k((0, 0)) == 'unknown'


def test_side_turns_allow_a_turn_on_a_module_entered_from_flat():
    # 14 Nov L5g: course 2, the ladder's far end not seen yet. Without side_turns the node
    # would carry the robot through, so the plan went round 9 unseen tiles; with SideCross the
    # robot stops on the ladder itself: over it and left.
    from lite3_tiles.planner import from_tile_map, plan, PlanParams
    from lite3_tiles.tiles import edge_key, EdgeInfo, TileGrid, TileInfo, TileMap
    tm = TileMap(TileGrid(0.0, 0.0, 0.0))
    tm.tiles[(0, 0)] = TileInfo(kind='flat')
    for t, k in {(1, 0): 'uneven', (1, 1): 'uneven', (0, -1): 'blocked'}.items():
        tm.tiles[t] = TileInfo(kind=k)
    for (a, b), st in {((0, -1), (0, 0)): 'wall', ((0, 0), (1, 0)): 'open',
                       ((0, 1), (1, 1)): 'wall', ((1, -1), (1, 0)): 'wall',
                       ((1, 0), (1, 1)): 'open', ((1, 1), (2, 1)): 'wall'}.items():
        tm.edges[edge_key(a, b)] = EdgeInfo(st)
    kind, edge = from_tile_map(tm)
    off = plan(kind, edge, (0, 0), 0, (1, 1), known=list(tm.tiles),
               p=PlanParams(module_stop_cost=0.0))
    assert len(off.steps) > 3
    on = plan(kind, edge, (0, 0), 0, (1, 1), known=list(tm.tiles),
              p=PlanParams(module_stop_cost=0.0, side_turns=True))
    assert [s.action for s in on.steps] == ['forward', 'left', 'forward'], on.steps
    # 22 Nov: with the module stop turns (the CROSS stops on the module), the same turn at the
    # stop's extra cost; dearer than SideCross's
    stop = plan(kind, edge, (0, 0), 0, (1, 1), known=list(tm.tiles))
    assert [s.action for s in stop.steps] == ['forward', 'left', 'forward'], stop.steps
    assert stop.cost == on.cost + PlanParams().module_stop_cost


def test_side_turns_respect_side_min_gap():
    # 15 Nov simulator: the planner turned on modules behind narrow doorways where the
    # executor would not go sideways (side_min_gap); the node then carried the robot through.
    from lite3_tiles.planner import from_tile_map, plan, PlanParams
    from lite3_tiles.tiles import edge_key, EdgeInfo, TileGrid, TileInfo, TileMap
    tm = TileMap(TileGrid(0.0, 0.0, 0.0))
    tm.tiles[(0, 0)] = TileInfo(kind='flat')
    for t, k in {(1, 0): 'uneven', (1, 1): 'uneven', (0, -1): 'blocked'}.items():
        tm.tiles[t] = TileInfo(kind=k)
    for (a, b), st in {((0, -1), (0, 0)): 'wall', ((0, 0), (1, 0)): 'open',
                       ((0, 1), (1, 1)): 'wall', ((1, -1), (1, 0)): 'wall',
                       ((1, 0), (1, 1)): 'open', ((1, 1), (2, 1)): 'wall'}.items():
        tm.edges[edge_key(a, b)] = EdgeInfo(st)
    tm.edge((0, 0), (1, 0)).gap = 0.45
    kind, edge = from_tile_map(tm)
    narrow = plan(kind, edge, (0, 0), 0, (1, 1), known=list(tm.tiles),
                  p=PlanParams(module_stop_cost=0.0, side_turns=True, side_min_gap=0.75))
    assert [s.action for s in narrow.steps] != ['forward', 'left', 'forward']
    wide = plan(kind, edge, (0, 0), 0, (1, 1), known=list(tm.tiles),
                p=PlanParams(module_stop_cost=0.0, side_turns=True, side_min_gap=0.40))
    assert [s.action for s in wide.steps] == ['forward', 'left', 'forward'], wide.steps


def _ladder_corner_map():
    from lite3_tiles.tiles import edge_key, EdgeInfo, TileGrid, TileInfo, TileMap
    tm = TileMap(TileGrid(0.0, 0.0, 0.0))
    tm.tiles[(0, 0)] = TileInfo(kind='flat')
    for t, k in {(1, 0): 'uneven', (1, 1): 'uneven', (0, -1): 'blocked'}.items():
        tm.tiles[t] = TileInfo(kind=k)
    for (a, b), st in {((0, -1), (0, 0)): 'wall', ((0, 0), (1, 0)): 'open',
                       ((0, 1), (1, 1)): 'wall', ((1, -1), (1, 0)): 'wall',
                       ((1, 0), (1, 1)): 'open', ((1, 1), (2, 1)): 'wall'}.items():
        tm.edges[edge_key(a, b)] = EdgeInfo(st)
    return tm


def test_side_cases_turn_only_on_an_identified_ladder_met_as_allowed():
    # PLAN_ladder.md: with ladder_detect, SideCross (and so the planner's turn on a module with
    # a way on ahead) only onto a ladder; entered along +u, slots along v = case C, along u = D.
    from lite3_tiles.planner import from_tile_map, plan, PlanParams
    tm = _ladder_corner_map()
    side = ['forward', 'left', 'forward']

    def acts(cases, module):
        tm.modules = {(1, 0): module} if module else {}
        kind, edge = from_tile_map(tm)
        pl = plan(kind, edge, (0, 0), 0, (1, 1), known=list(tm.tiles),
                  p=PlanParams(module_stop_cost=0.0, side_turns=True, side_cases=cases))
        return [s.action for s in pl.steps]
    assert acts('', None) == side                          # '' = any module (ladder_detect off)
    assert acts('C', None) != side                         # kind not known: no turn there
    assert acts('C', ('blocks', None)) != side
    assert acts('C', ('ramps', None)) != side
    assert acts('C', ('ladder', 'v')) == side              # case C
    assert acts('C', ('ladder', 'u')) != side              # case D, not allowed
    assert acts('CD', ('ladder', 'u')) == side
    assert acts('D', ('ladder', 'v')) != side


def test_the_identifier_overrides_a_flat_map_reading_of_a_module():
    # Agent C (17 Nov review): a module that reads 'flat' on the map at planning time was
    # planned as a flat WALK, in the flat gait. The module identifier's kind wins: a module
    # is 'uneven' (CROSS). An identifier 'flat' on a map-'uneven' tile (course 2's low tile)
    # and the start tile stay as they are.
    tm = TileMap(TileGrid(0.0, 0.0, 0.0))
    tm.tiles[(0, 0)] = TileInfo(kind='flat', visited=True)
    tm.tiles[(1, 0)] = TileInfo(kind='flat')
    tm.tiles[(2, 0)] = TileInfo(kind='uneven')
    tm.modules[(1, 0)] = ('ramps', None)
    tm.modules[(2, 0)] = ('flat', None)
    tm.modules[(0, 0)] = ('blocks', None)            # a misreading under the robot
    tm.__dict__['stood_flat'] = {(0, 0)}
    kind, _ = from_tile_map(tm)
    assert kind((1, 0)) == 'uneven'
    assert kind((2, 0)) == 'uneven'                  # the map's reading kept
    assert kind((0, 0)) == 'flat'                    # the start tile: stood on as flat
    tm.modules[(1, 0)] = ('unsure', None)
    assert from_tile_map(tm)[0]((1, 0)) == 'flat'
