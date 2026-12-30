# Every terrain cell known so far, re-sent at ~1 Hz on /terrain/cells (latched: transient local).
std_msgs/Header header                  # frame_id: map
TerrainCell[] cells
