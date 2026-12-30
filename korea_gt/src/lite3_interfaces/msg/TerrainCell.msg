# One uneven-terrain cell the terrain detector found (terrain teammate). All poses in the map frame.
string id                               # stable while the cell is seen (e.g. "blocks_1")
string type                             # blocks | slats | ramp | step_box | unknown
geometry_msgs/Polygon outline           # cell outline on the floor, map frame (z ignored)
geometry_msgs/Pose entry                # where to stand before crossing, facing the cell
geometry_msgs/Pose exit                 # where the crossing should end
bool crossable                          # false = go around it, never into it
float32 confidence                      # 0..1
