# The step detector's latest view, boiled down for the behaviour tree (lite3_climb stairs_status).
builtin_interfaces/Time stamp
bool stairs_ahead     # a climbable riser up, at a distance the climb routine starts from
float32 distance      # m from base_link to the first riser (NaN if none)
float32 step_height   # m, first riser (NaN if none)
float32 turn_deg      # deg to turn to be square to the stairs (NaN if not known)
string why            # when not stairs_ahead: what the detector sees instead
