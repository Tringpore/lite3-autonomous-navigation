"""The decision view and tile cost map for RViz (decision_viz, 21 Nov)."""
from lite3_tiles import decision_viz as dv
from lite3_tiles.tiles import edge_key, EdgeInfo, TileGrid, TileInfo, TileMap


def corridor():
    tm = TileMap(TileGrid(0.0, 0.0, 0.0))
    for t in ((0, 0), (1, 0), (2, 0)):
        tm.tiles[t] = TileInfo(kind='flat')
    tm.edges[edge_key((0, 0), (1, 0))] = EdgeInfo('open')
    tm.edges[edge_key((1, 0), (2, 0))] = EdgeInfo('wall')
    return tm


def test_costs_grow_with_distance_and_walls_are_unreachable():
    tm = corridor()
    costs, _ = dv.tile_costs(tm, (0, 0), 0)
    assert costs[(0, 0)] == 0.0 and costs[(1, 0)] > 0.0
    assert costs[(2, 0)] is None or costs[(2, 0)] > costs[(1, 0)]
    s = dv.DecisionState(robot_tile=(0, 0), heading=0)
    w, h, origin, res, data = dv.cost_grid(tm, s)
    assert len(data) == w * h and res == 1.0
    assert all(v == -1 or 1 <= v <= 100 for v in data)


def test_markers_show_goal_plan_now_and_rooms():
    tm = corridor()
    tm.rooms = {(1, 0): (0, 0)}
    tm.room_off_limits = {(1, 0)}
    s = dv.DecisionState(robot_tile=(0, 0), robot_xy=(0.0, 0.0), goal=(1, 0), why='explore',
                         steps=[('forward', (1, 0))], now='CROSS -> (1, 0)')
    items = dv.markers(tm, s)
    ns = {it['ns'] for it in items}
    assert {'goal', 'plan', 'now', 'rooms'} <= ns
    texts = [it.get('text', '') for it in items]
    assert any(x == 'goal: explore' for x in texts)
    assert any('off-limits' in x for x in texts)
    goal = [it for it in items if it['ns'] == 'goal' and it['type'] == 'text'][0]
    room = [it for it in items if it['ns'] == 'rooms'][0]
    assert goal['xy'][1] > 0.2 and room['xy'][1] < 0.2       # on opposite edges of the tile


def test_labels_are_short_for_rviz():
    # 22 Nov V54 replay: RViz 2 leaves a wide gap per space; a long line ran over three tiles
    assert dv.short('arrived at (1, 1) | done at -0.3 deg off') == 'arrived at (1,1)'
    assert len(dv.short('x' * 80)) == 32 and dv.short('x' * 80).endswith('...')
    s = dv.mission_state(None)
    assert '·' not in s.now


def test_markers_show_the_curtains_judged():
    tm = corridor()
    k = edge_key((1, 0), (2, 0))
    tm.set_curtain(k)
    items = dv.markers(tm, dv.DecisionState())
    assert any(it['ns'] == 'curtains' and it['text'] == 'curtain' for it in items)
    tm.edges[k] = EdgeInfo('wall', fixed=True, checked=True)
    tm.not_curtains.add(k)
    items = dv.markers(tm, dv.DecisionState())
    assert any(it['ns'] == 'curtains' and it['text'] == 'not a curtain' for it in items)


def test_why_of_a_mission():
    class M:
        status, room_look, room_wait, stairs_looking, junction = 'RUNNING', None, None, None, None
        exit_beyond, looking, mode, ex = None, False, 'EXPLORE', None
    m = M()
    assert dv.why_of(m) == 'explore'
    m.stairs_looking = (0, 2)
    assert dv.why_of(m) == 'stairs look'
