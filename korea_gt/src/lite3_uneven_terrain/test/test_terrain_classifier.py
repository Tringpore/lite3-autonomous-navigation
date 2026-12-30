"""Terrain classifier on synthetic height maps."""

from conftest import analyze, box_patch, features_of, make_map
from lite3_uneven_terrain.common import FOOT_FLAT, FOOT_UNEVEN, FOOT_UNKNOWN, TerrainClass
from lite3_uneven_terrain.params import Params
from lite3_uneven_terrain.terrain_classifier import (corridor_scan, estimate_ground,
                                                     feet_report, label_regions,
                                                     min_distance_to_uneven)
import numpy as np
import pytest


def flat(x, y):
    return np.zeros_like(x)


def test_flat_floor_has_no_uneven_cells():
    rng = np.random.default_rng(0)
    m = make_map(lambda x, y: rng.normal(0.0, 0.004, x.shape))
    a = analyze(m)
    assert a.count(TerrainClass.UNEVEN) == 0
    assert a.count(TerrainClass.FLAT) > 0.95 * m.n * m.n


def test_sample_patch_is_one_eligible_region():
    """50 x 50 cm patch with 15 cm steps, like the photographed test terrain."""
    def patch(x, y):
        h = np.where((x >= 2.0) & (x < 2.5) & (np.abs(y) < 0.25), 0.03, 0.0)
        h = np.where((x >= 2.05) & (x < 2.5) & (y < 0) & (y > -0.25), 0.15, h)
        return h
    a = analyze(make_map(patch))
    assert len(a.region_sizes) == 1
    lbl = next(iter(a.region_sizes))
    assert lbl in a.eligible
    assert a.region_max_height[lbl] == pytest.approx(0.15, abs=0.01)
    m = make_map(patch)
    g = m.geometry
    idx = np.argwhere(a.labels == lbl)
    xy = g.index_to_world(idx[:, 0], idx[:, 1])
    # Region covers the patch, grown by at most about one cell.
    assert xy[:, 0].min() >= 2.0 - 0.06
    assert xy[:, 0].max() <= 2.5 + 0.06


def test_low_lip_alone_is_not_uneven():
    a = analyze(make_map(box_patch(2.0, 2.5, -0.25, 0.25, 0.03)))
    assert a.count(TerrainClass.UNEVEN) == 0


def test_gentle_ramp_detected_by_slope_or_height():
    def ramp(x, y):
        return np.where((x >= 2.0) & (x < 2.5), (x - 2.0) * 0.6, 0.0)   # 31 deg
    a = analyze(make_map(ramp))
    assert a.count(TerrainClass.UNEVEN) > 0


def test_raised_plateau_flagged_by_height():
    a = analyze(make_map(box_patch(2.0, 2.6, -0.3, 0.3, 0.10)))
    m = make_map(box_patch(2.0, 2.6, -0.3, 0.3, 0.10))
    ix, iy, _ = m.geometry.world_to_index(np.array([2.3, 0.0]))
    assert a.classes[ix, iy] == TerrainClass.UNEVEN    # flat top, but 10 cm up


def test_tall_region_is_not_eligible():
    h = Params().classifier.max_region_height + 0.005       # under the obstacle height
    a = analyze(make_map(box_patch(2.0, 2.6, -0.3, 0.3, h)))
    assert a.eligible == set()
    assert len(a.too_high) == 1


def test_wall_is_obstacle_and_floor_next_to_it_stays_flat():
    m = make_map(flat, obstacle_fn=lambda x, y: (np.abs(y - 0.5) < 0.02) & (x > 1.0))
    m.height[m.height > 0.2] = 0.27       # a wall seen only low down: still an obstacle
    a = analyze(m)
    assert a.count(TerrainClass.OBSTACLE) > 0
    assert a.count(TerrainClass.UNEVEN) == 0


def test_small_noise_blob_removed():
    a = analyze(make_map(box_patch(2.0, 2.04, 0.0, 0.04, 0.08)))
    # one 4 cm cell plus its grown border is below min_region_cells
    assert a.count(TerrainClass.UNEVEN) == 0
    assert a.noise_regions_removed >= 1


def test_unknown_cells_stay_unknown():
    m = make_map(flat)
    m.variance[:, :] = 0.1 ** 2           # cells nobody has seen for a long time
    a = analyze(m)
    assert a.count(TerrainClass.UNKNOWN) == m.n * m.n


def test_label_regions_8_connected():
    mask = np.zeros((6, 6), dtype=bool)
    mask[1, 1] = mask[2, 2] = True         # diagonal neighbours: one region
    mask[4, 4] = True
    labels, sizes = label_regions(mask)
    assert len(sizes) == 2
    assert labels[1, 1] == labels[2, 2]


class TestCorridor:

    def setup_method(self):
        self.m = make_map(box_patch(2.0, 2.5, -0.25, 0.25, 0.15))
        self.a = analyze(self.m)
        self.g = self.m.geometry

    def test_forward_hit_distance(self):
        hit = corridor_scan(self.a, self.g, (1.0, 0.0), (1.0, 0.0), 1.5, 0.25)
        assert hit is not None
        assert hit.distance == pytest.approx(1.0, abs=0.06)

    def test_out_of_range_no_hit(self):
        assert corridor_scan(self.a, self.g, (0.0, 0.0), (1.0, 0.0), 1.2, 0.25) is None

    def test_lateral_travel_hits(self):
        # Robot beside the patch, walking sideways (+y in world).
        hit = corridor_scan(self.a, self.g, (2.25, -1.0), (0.0, 1.0), 1.2, 0.25)
        assert hit is not None
        assert hit.distance == pytest.approx(0.75, abs=0.06)

    def test_corridor_misses_patch_to_the_side(self):
        assert corridor_scan(self.a, self.g, (1.0, 1.0), (1.0, 0.0), 1.5, 0.25) is None


def test_feet_report_and_distance():
    m = make_map(box_patch(2.0, 2.5, -0.25, 0.25, 0.15))
    a = analyze(m)
    g = m.geometry
    feet = np.array([[2.2, 0.1],      # on the patch
                     [1.5, 0.0],      # on the floor
                     [50.0, 50.0]])   # outside the map
    rep = feet_report(a, g, feet, 0.04)
    assert rep.status == [FOOT_UNEVEN, FOOT_FLAT, FOOT_UNKNOWN]
    assert rep.count(FOOT_FLAT) == 1
    d = min_distance_to_uneven(a, g, np.array([[1.5, 0.0]]))
    assert d == pytest.approx(0.48, abs=0.05)
    assert min_distance_to_uneven(a, g, np.array([[-2.0, 0.0]]), 0.5) is None


def test_ground_estimate_uses_smooth_cells():
    p = Params()
    m = make_map(lambda x, y: np.full_like(x, 0.37))
    f = features_of(m, 0.37, p)
    est, count = estimate_ground(f, m.geometry, (0.0, 0.0), p.classifier, p.ground)
    assert est == pytest.approx(0.37)
    assert count > p.ground.min_cells


def test_ground_estimate_needs_enough_cells():
    p = Params()
    m = make_map(flat)
    m.height[:] = np.nan
    f = features_of(m, 0.0, p)
    est, _ = estimate_ground(f, m.geometry, (0.0, 0.0), p.classifier, p.ground)
    assert est is None


# ------------------------------------------------------------ mapper step layer
def test_mapper_step_layer_is_used_and_matches_the_mapper():
    from lite3_elevation_mapper.grid import ElevationGrid
    from lite3_uneven_terrain.map_input import mapper_step
    rng = np.random.default_rng(0)
    h = rng.uniform(0.0, 0.1, (20, 20))
    g = ElevationGrid(0.8, 0.04)
    g.height = h.astype(np.float32)
    assert np.allclose(mapper_step(h), g.step_height(), atol=1e-6)


def test_wall_does_not_make_the_floor_beside_it_rough():
    """The mapper's step next to a 0.55 m wall is huge; the masked recompute is not."""
    wall = lambda x, y: (np.abs(y - 0.6) < 0.03) & (x > 1.0) & (x < 3.0)  # noqa: E731
    p = Params()
    m = make_map(lambda x, y: np.zeros_like(x), p, obstacle_fn=wall)
    a = analyze(m, p=p)
    g = m.geometry
    ix, iy, _ = g.world_to_index(np.array([2.0, 0.6 - 0.07]))
    assert m.step[ix, iy] > 0.5 or m.step[ix, iy + 1] > 0.5, 'mapper step sees the wall'
    assert a.classes[ix, iy] == TerrainClass.FLAT


def test_mapper_step_marks_a_block_edge():
    p = Params()
    m = make_map(box_patch(2.0, 2.4, -0.2, 0.2, 0.10), p)
    a = analyze(m, p=p)
    ix, iy, _ = m.geometry.world_to_index(np.array([1.98, 0.0]))
    assert m.step[ix, iy] == pytest.approx(0.10, abs=1e-6)
    assert a.classes[ix, iy] == TerrainClass.UNEVEN


def test_floor_estimate_ignores_a_module_top_in_view():
    """wedge_still bag: a box top filling the view must not become the floor."""
    p = Params()
    m = make_map(box_patch(0.5, 1.6, -1.2, 1.2, 0.17), p)     # big flat top, 17 cm up
    f = features_of(m, 0.0, p)
    g = m.geometry
    ii, jj = np.meshgrid(np.arange(g.n), np.arange(g.n), indexing='ij')
    xy = g.index_to_world(ii, jj)
    f.elev[(xy[..., 0] < 0.2) | (np.abs(xy[..., 1]) > 1.2)] = np.nan   # floor strip only
    on = ~np.isnan(f.elev) & ((xy[..., 0] ** 2 + xy[..., 1] ** 2) <= p.ground.ring_radius ** 2)
    top = on & (xy[..., 0] >= 0.5)
    assert top.sum() > (on & ~top).sum(), 'test setup: the box top is most of the cells'
    est, n = estimate_ground(f, g, (0.0, 0.0), p.classifier, p.ground)
    assert est == pytest.approx(0.0, abs=0.01) and n >= p.ground.min_cells


def test_floor_estimate_from_on_top_of_the_terrain():
    """Robot standing on a raised block: the floor around it is still the floor."""
    p = Params()
    m = make_map(box_patch(-0.4, 0.4, -0.3, 0.3, 0.15), p)
    f = features_of(m, 0.0, p)
    est, _ = estimate_ground(f, m.geometry, (0.0, 0.0), p.classifier, p.ground)
    assert est == pytest.approx(0.0, abs=0.01)


# ------------------------------------------------------- stairs check: wall vs tread
def _low_step_next_to(thickness):
    """Build a 12 cm step with an obstacle (0.30 m) block `thickness` m deep behind it."""
    def fn(x, y):
        step = (x >= 2.0) & (x < 2.5) & (np.abs(y) < 0.4)
        block = (x >= 2.5) & (x < 2.5 + thickness) & (np.abs(y) < 0.4)
        return np.where(block, 0.30, np.where(step, 0.12, 0.0))
    return fn


def test_thin_wall_behind_rough_ground_is_not_stairs():
    """terrain_1/2 bags: the module's far wall, 3 to 4 cells thick, is not a stair tread."""
    a = analyze(make_map(_low_step_next_to(0.14)))
    assert a.eligible and not a.stairs


def test_deep_tread_behind_a_step_is_stairs():
    a = analyze(make_map(_low_step_next_to(0.24)))
    assert a.stairs and not a.eligible


def test_old_3_cell_platform_flagged_the_thin_wall():
    p = Params()
    p.classifier.stairs_platform_cells = 3
    a = analyze(make_map(_low_step_next_to(0.14)), p=p)
    assert a.stairs


def test_platform_size_must_be_odd():
    from lite3_uneven_terrain.params import validate_params
    p = Params()
    p.classifier.stairs_platform_cells = 4
    errors, _ = validate_params(p)
    assert any('stairs_platform_cells' in e for e in errors)
