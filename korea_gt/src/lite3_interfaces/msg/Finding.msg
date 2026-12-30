# Something seen that scores (scene / QR / people teammate), sent on /findings. The mission
# controller logs every one (CSV + RViz markers) and may react to it (e.g. a QR clue naming a room).
std_msgs/Header header                  # stamp: when the photo was taken; frame_id: map
string id                               # stable key so repeats of the same thing can be merged
string kind                             # survivor | room | hazard | qr | person | curtain | other
string label                            # e.g. "shop", "warning sign by electrical panel", QR text
geometry_msgs/Point position            # map frame (z ignored)
bool position_known                     # false = only "seen from the robot's pose", position = robot
float32 position_sigma                  # m, rough uncertainty (0 = unknown)
float32 confidence                      # 0..1
string evidence                         # one line: why (what the VLM / detector said)
string photo                            # path on robot-pc of the saved image ('' if none)
string source                           # node that made it (scene_node, qr_reader, people_detector)
