"""Parameters: defaults are valid and the YAML file matches them exactly."""

import os

from lite3_uneven_terrain.params import (flatten_params, Params, params_from_flat, parse_code,
                                         rugged_code_configured, validate_params)
import pytest
import yaml


YAML_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         'config', 'uneven_terrain.yaml')


def _flatten_yaml(d, prefix=''):
    out = {}
    for k, v in d.items():
        key = f'{prefix}.{k}' if prefix else k
        if isinstance(v, dict):
            out.update(_flatten_yaml(v, key))
        else:
            out[key] = v
    return out


def _yaml_params():
    with open(YAML_PATH) as f:
        data = yaml.safe_load(f)
    assert '/**' in data, 'YAML must use the /** wildcard so all package nodes share it'
    return _flatten_yaml(data['/**']['ros__parameters'])


def test_defaults_have_no_errors():
    errors, _ = validate_params(Params())
    assert errors == []


def test_default_is_safe():
    p = Params()
    assert p.node.dry_run is True, 'the package must never move the robot by default'
    assert p.safety.manual_on_abort is True


def test_rugged_code_is_rug_general():
    """The rugged gait is RUG general (official list; works across the terrain on Robot 3)."""
    p = Params()
    assert rugged_code_configured(p)
    assert parse_code(p.gait.rugged_code) == 0x21010401


def test_defaults_point_at_the_korea_gt_stack():
    t = Params().topics
    assert t.odom == '/odom'
    assert t.elevation_map == '/elevation_mapper/elevation_map'
    assert not hasattr(t, 'camera_cloud') and not hasattr(Params(), 'lidar_mount')


def test_yaml_keys_match_params_exactly():
    yaml_keys = set(_yaml_params())
    code_keys = set(flatten_params(Params()))
    assert yaml_keys - code_keys == set(), 'unknown keys in YAML'
    assert code_keys - yaml_keys == set(), 'parameters missing from YAML'


def test_yaml_types_match_defaults():
    """ROS rejects 1 for a float parameter, so check every type here."""
    defaults = flatten_params(Params())
    for key, value in _yaml_params().items():
        want = defaults[key].__class__
        assert isinstance(value, want) and isinstance(value, bool) == isinstance(
            defaults[key], bool), (
            f'{key}: YAML {type(value).__name__} vs default {type(defaults[key]).__name__}')


def test_yaml_values_equal_defaults():
    """The shipped YAML documents the defaults; change both together."""
    defaults = flatten_params(Params())
    for key, value in _yaml_params().items():
        if isinstance(value, float):
            assert value == pytest.approx(defaults[key]), key
        else:
            assert value == defaults[key], key


def test_round_trip():
    p = Params()
    p.height_map.max_std = 0.07
    q = params_from_flat(flatten_params(p))
    assert q.height_map.max_std == 0.07


def test_unknown_key_rejected():
    with pytest.raises(ValueError):
        params_from_flat({'height_map.not_a_field': 1.0})


def test_wrong_type_rejected():
    with pytest.raises(ValueError):
        params_from_flat({'gait.send_times': 2.5})
    with pytest.raises(ValueError):
        params_from_flat({'node.dry_run': 1})


def test_int_promoted_to_float():
    assert params_from_flat({'height_map.max_std': 1}).height_map.max_std == 1.0


def test_parse_code():
    assert parse_code('0x21010300') == 0x21010300
    assert parse_code(' 0x21010C03 ') == 0x21010C03
    assert parse_code(42) == 42
    with pytest.raises(ValueError):
        parse_code('rugged')


def test_validation_catches_bad_values():
    p = Params()
    p.classifier.step_window = 4
    p.trigger.lookahead = 0.05
    p.gait.flat_code = '0x0'
    errors, _ = validate_params(p)
    assert any('step_window' in e for e in errors)
    assert any('lookahead' in e for e in errors)
    assert any('flat_code' in e for e in errors)


def test_validation_warns_on_live_without_step_mode():
    p = Params()
    p.node.dry_run = False
    _, warnings = validate_params(p)
    assert any('step_mode' in w for w in warnings)
