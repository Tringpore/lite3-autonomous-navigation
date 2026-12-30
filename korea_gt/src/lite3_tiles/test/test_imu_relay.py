"""23 Nov: the IMU relay around the course bridge (lite3_tiles.imu_relay)."""

from lite3_tiles.imu_relay import Counter, DEFAULT_PAIRS, OUT_QOS, parse_pairs
import pytest
from rclpy.qos import ReliabilityPolicy


def test_the_default_pairs_relay_both_imus_under_new_names():
    assert parse_pairs(DEFAULT_PAIRS) == [('/livox/imu', '/livox/imu_full'),
                                          ('/imu/data', '/imu/data_full')]


@pytest.mark.parametrize('bad', ['', '/a', '/a:', ':/b', '/a:/a', '/a:/b,/c'])
def test_bad_pairs_are_refused(bad):
    with pytest.raises(ValueError):
        parse_pairs(bad)


def test_the_counter_reports_and_resets():
    c = Counter(['/a', '/b'])
    for _ in range(3):
        c.hit('/a')
    assert c.take() == {'/a': 3, '/b': 0}
    assert c.take() == {'/a': 0, '/b': 0}


def test_reliable_out_for_fast_lio():
    """FAST-LIO subscribes with the default (reliable) QoS: a best-effort relay feeds nothing."""
    assert OUT_QOS.reliability == ReliabilityPolicy.RELIABLE


def test_the_launch_file_starts_the_relay_and_remaps_the_readers():
    import os
    src = open(os.path.join(os.path.dirname(__file__), '..', 'launch', 'tiles.launch.py')).read()
    i_relay = src.index("executable='imu_relay'")
    i_remap = src.index("SetRemap(src='/imu/data', dst='/imu/data_full'")
    i_fl = src.index("'fastlio_restartable.launch.py'")
    i_exec = src.index("executable='tile_executor'")
    i_climb = src.index("executable='climb_action_server'")
    assert i_relay < i_remap < i_fl < i_climb and i_remap < i_exec, \
        'the relay before the remaps (it keeps its own names); every reader after them'
