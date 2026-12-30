"""OdomFilter with max_speed (22 Nov review): the robot's own motion is no jump."""
from lite3_climb.descent import OdomFilter


def run(speed, rate=10.0, secs=3.0, max_speed=0.8, gap_every=4, gap=0.17):
    f = OdomFilter(0.05, 10, max_speed)
    t = x = 0.0
    k = 0
    while t < secs:
        dt = gap if k % gap_every == 0 else 1.0 / rate
        t += dt
        x += speed * dt
        f.accept(t, x, 0.0)
        k += 1
    return f


def test_walking_and_the_dash_are_no_jumps():
    for v in (0.15, 0.45, 0.55, 0.78):
        f = run(v)
        assert not f.bad and not f.rejected, v


def test_a_real_jump_is_still_caught_and_fixed_limit_without_max_speed():
    f = OdomFilter(0.05, 10, 0.8)
    f.accept(0.0, 0.0, 0.0)
    assert not f.accept(0.1, 0.4, 0.0)            # 40 cm in 0.1 s: a jump
    old = run(0.55, max_speed=0.0)                # the climb's filter as before: latches
    assert old.bad


def test_a_lasting_shift_far_up_or_down_is_not_taken_f34():
    # 23 Nov F34: FAST-LIO 1.3 m sideways and 2.1 m down in a turn on the spot, taken in
    # 'shifted and stayed' steps; the robot thought it was a tile over.
    f = OdomFilter(0.05, 10, 0.8, z_jump_max=0.15)
    assert f.accept(0.0, 1.0, 0.0, 0.0)
    for k in range(1, 12):
        f.accept(0.1 * k, 1.0, 0.30, -0.5)       # 30 cm over, 50 cm down, steady there
    assert f.bad and f.last[2] == 0.0, 'never taken: keeps jumping (the latch, the restart)'
    g = OdomFilter(0.05, 10, 0.8, z_jump_max=0.15)
    assert g.accept(0.0, 1.0, 0.0, 0.0)
    for k in range(1, 5):
        g.accept(0.1 * k, 1.0, 0.30, 0.02)       # level: the shift is taken as before
    assert g.last[2] == 0.30 and not g.bad
