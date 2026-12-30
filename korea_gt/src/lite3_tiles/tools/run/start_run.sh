#!/usr/bin/env bash
# One command for a tile run on the robot: checks first, then a tmux session `run` with two windows.
#
#   bash ~/ws_tiles/src/lite3_tiles/tools/run/start_run.sh V3 group06_XXXX --mission "find the ..."
#   bash ~/ws_tiles/src/lite3_tiles/tools/run/start_run.sh V3            # asks for the pin (not echoed)
#   bash ~/ws_tiles/src/lite3_tiles/tools/run/start_run.sh V4 --no-vision --curtain 0,2:0,3
#   RUN_WS=~/ws_bt bash ~/ws_bt/src/lite3_tiles/tools/run/start_run.sh P3 --tasks ~/tasks.json --post
#
# RUN_WS (environment): the workspace the panes run our code from, sourced last (default ~/ws_tiles).
# The checks fail if the panes would find lite3_bt anywhere else, or if its bt_runner is older than
# its source there. Free space: RUN_MIN_FREE_GB (default 5, whole GB).
#
# Options:
#   --curtain i,j:i,j   exit curtain by hand (tiles.launch.py curtain_last; ';' between several), default none
#   --arena IxJ         the course size in tiles, either way round (default 3x5, the competition's;
#                       the lab's courses 2 and 3: --arena 2x3; none: no limit)
#   --mission "text"    the day's task words for scene_node
#   --tasks FILE        tasks file for task_reporter (default ~/tasks.json)
#   --post              task_reporter really POSTs (default: dry run)
#   --no-guess          no best-guess reports for tasks without a finding (default: guesses from 30 s)
#   --guess-after S     first best guesses S seconds after task_reporter starts (default 30)
#   --no-vision         no vision window (no scene_node, cv_findings, task_reporter; no pin needed)
#   --no-detector       no curtain detector window (the YOLO model, lite3_tiles.survivor_live; default
#                       on: ~/cvenv, ~/models/v3/best_openvino_model, cores 0-3 at nice 10, its log
#                       ~/detector_<RUN>.log and photos ~/survivor_<RUN>/; RUN_DETECTOR_VENV /
#                       RUN_DETECTOR_MODEL to change them). Without it curtains read as walls.
#   --no-body-camera    no QR grabs from the robot body's camera (the colour camera only). With it on
#                       (default) each room photo opens the body camera ~1-2 s, then closes it, and
#                       the robot holds 3.0 s per photo (room_photo_s) so it stands still meanwhile
#   --launch "k:=v ..." extra tiles.launch.py arguments for T1 (e.g. "ladder_arc:=false arc_speed:=0.10")
#   --full-bag          the run bag records the colour camera, the lidar cloud, the depth images and
#                       /joint_states too (they starved the IMU in V5-V12, V16-V17; default: light)
#   --no-fastlio-restart  FAST-LIO as the course starts it, no automatic restart when it stays lost
#                       (default: tiles.launch.py fastlio_restart:=true, docs/LAB_fastlio_restart.md)
#   --stairs-ai         the stairs in the AI gait (tiles.launch.py stairs_ai:=true; 20 Nov S1: 0.60 m/s)
#   --goal I,J          TREE pane: the command `goal I J` to tile_executor instead of the course tree
#   --force             open the session although a non-safety check failed (the lite3_manual check
#                       can never be overridden)
#   --detach            do not attach at the end (tmux attach -t run later)
#   --dry-run           run the checks, print every pane's command, open nothing
#
# Window `nav`:    STOP (lite3_auto typed, not entered) | T1 launch | preflight, then the bag on Enter
#                  | key lines of the T1 log | TREE (bt_runner typed, not entered: Enter starts the run)
# Window `vision`: scene_node | cv_findings | task_reporter | filtered vision logs (tiled 2x2)
#                  Each gets the run name (-p run:=<RUN>) and writes its own files: ~/scene_log_<RUN>/,
#                  ~/findings_<RUN>.csv, ~/task_reports_<RUN>.jsonl (fetch.sh <RUN> takes only those)
# Resume after a stop (teleop at a penalty): Ctrl-c in TREE (stops the robot, T1 and its map kept),
# drive it by hand, lite3_auto in STOP, then Up + Enter in TREE: it resumes from where the robot is.
# Stop with stop_run.sh (same folder). The group pin is passed to the panes through the tmux session
# environment (memory only); it is never written to a file, a log name or a typed command line.
#
# For testing (all optional): RUN_ENV (the source line typed in every pane), RUN_SKIP_REMOTE_CHECKS=1
# (skip the checks that need the robot), RUN_TMUX_SOCKET (tmux -L <socket>), RUN_SESSION (default run),
# RUN_PANE_SHELL (the shell command each pane starts), RUN_VENV, RUN_VLM_URL, RUN_MIN_FREE_GB.

set -u

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SESSION=${RUN_SESSION:-run}
SOCK=${RUN_TMUX_SOCKET:-}
# The search paths are emptied first (21 Nov): the colcon setup scripts add a path only if it is
# not there yet and never move one already there, so in a shell (or tmux server) that had sourced
# ~/ws_tiles before, sourcing ~/korea_gt put its old lite3_uneven_terrain in front and ~/ws_tiles
# could not win it back (tile_executor: "'AlignParams' object has no attribute 'lane_bias'").
# RUN_WS: the workspace the panes run our code from (sourced last): ~/ws_bt, ws_bt or /home/user/ws_bt.
WS=${RUN_WS:-$HOME/ws_tiles}
WS=${WS/#\~/$HOME}
[[ $WS == /* ]] || WS="$HOME/$WS"
WS=${WS%/}
WS_SHOW=${WS/#$HOME/\~}
[[ $WS =~ ^[A-Za-z0-9_./-]+$ ]] || { echo "start_run: RUN_WS '$WS': letters, digits, _ . / - only" >&2; exit 2; }
ENV_LINE=${RUN_ENV:-"unset AMENT_PREFIX_PATH COLCON_PREFIX_PATH PYTHONPATH CMAKE_PREFIX_PATH && source ~/.bashrc && source ~/ros2_ws/install/setup.bash && source ~/lite3_ws/install/setup.bash && source ~/korea_gt/install/setup.bash && source $WS/install/setup.bash && export ROS_DOMAIN_ID=6"}
# scene_node's Python: our ~/tiles_venv (system OpenCV + zxing-cpp, 19 Nov) if there, else the teammate's
VENV=${RUN_VENV:-$( [ -x "$HOME/tiles_venv/bin/python" ] && echo "$HOME/tiles_venv" || echo "$HOME/haikal_venv" )}
BODY_URL=${RUN_BODY_URL:-rtsp://192.0.2.120:8554/test}
VLM_URL=${RUN_VLM_URL:-http://198.51.100.141:8000/health}
MIN_FREE_GB=${RUN_MIN_FREE_GB:-5}
GROUP_RE='^group[0-9]{2}_[A-Za-z0-9]{4}$'

tm() { if [ -n "$SOCK" ]; then command tmux -L "$SOCK" "$@"; else command tmux "$@"; fi; }
die() { echo "start_run: $*" >&2; exit 2; }
usage() { sed -n '2,/^# Window .vision/p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }

# ---------------------------------------------------------------- arguments
LAUNCH_ARGS="" GOAL="" STAIRS_AI=false FL_RESTART=true FULL_BAG=0
GUESS=1 GUESS_AFTER=30
RUN="" PIN="" CURTAIN=none ARENA=3x5 MISSION="" TASKS="$HOME/tasks.json" POST=0 VISION=1 BODY=1 FORCE=0 DETACH=0 DRY=0
DETECTOR=1 DVENV=${RUN_DETECTOR_VENV:-$HOME/cvenv} DMODEL=${RUN_DETECTOR_MODEL:-$HOME/models/v3/best_openvino_model}
pos=()
while [ $# -gt 0 ]; do
    case "$1" in
        --curtain) [ $# -ge 2 ] || die "--curtain needs a value"; CURTAIN=$2; shift 2 ;;
        --arena)   [ $# -ge 2 ] || die "--arena needs a value"; ARENA=$2; shift 2 ;;
        --mission) [ $# -ge 2 ] || die "--mission needs a value"; MISSION=$2; shift 2 ;;
        --tasks)   [ $# -ge 2 ] || die "--tasks needs a value"; TASKS=$2; shift 2 ;;
        --post)      POST=1; shift ;;
        --no-guess)  GUESS=0; shift ;;
        --guess-after) [ $# -ge 2 ] || die "--guess-after needs a value"; GUESS_AFTER=$2; shift 2 ;;
        --stairs-ai) STAIRS_AI=true; shift ;;
        --no-fastlio-restart) FL_RESTART=false; shift ;;
        --full-bag) FULL_BAG=1; shift ;;
        --launch) [ $# -ge 2 ] || die "--launch needs a value"; LAUNCH_ARGS=$2; shift 2 ;;
        --goal)   [ $# -ge 2 ] || die "--goal needs a value"; GOAL=$2; shift 2 ;;
        --no-vision) VISION=0; shift ;;
        --no-detector) DETECTOR=0; shift ;;
        --no-body-camera) BODY=0; shift ;;
        --force)     FORCE=1; shift ;;
        --detach)    DETACH=1; shift ;;
        --dry-run)   DRY=1; shift ;;
        -h|--help)   usage; exit 0 ;;
        --) shift; while [ $# -gt 0 ]; do pos+=("$1"); shift; done ;;
        -*) die "unknown option $1 (see --help)" ;;
        *)  pos+=("$1"); shift ;;
    esac
done
[ ${#pos[@]} -ge 1 ] || { usage; die "give a run name, e.g. V3"; }
[ ${#pos[@]} -le 2 ] || die "too many arguments: ${pos[*]:2} (quote the mission text: --mission \"...\")"
RUN=${pos[0]}
[ ${#pos[@]} -eq 2 ] && PIN=${pos[1]}
[[ $RUN =~ ^[A-Za-z0-9_]+$ ]] || die "run name '$RUN': letters, digits and _ only"
[[ $CURTAIN == none || $CURTAIN =~ ^-?[0-9]+,-?[0-9]+:-?[0-9]+,-?[0-9]+(\;-?[0-9]+,-?[0-9]+:-?[0-9]+,-?[0-9]+)*$ ]] \
    || die "--curtain '$CURTAIN': expected i,j:i,j (several joined by ;) or none"
[[ $ARENA == none || $ARENA =~ ^[1-9][0-9]*x[1-9][0-9]*$ ]] \
    || die "--arena '$ARENA': expected IxJ, e.g. 3x5 or 2x3, or none"
[[ -z $LAUNCH_ARGS || $LAUNCH_ARGS =~ ^[A-Za-z_][A-Za-z0-9_]*:=[A-Za-z0-9_.,:/-]+([[:space:]]+[A-Za-z_][A-Za-z0-9_]*:=[A-Za-z0-9_.,:/-]+)*$ ]] \
    || die "--launch '$LAUNCH_ARGS': expected name:=value pairs separated by spaces"
[[ -z $GOAL || $GOAL =~ ^-?[0-9]+,-?[0-9]+$ ]] || die "--goal '$GOAL': expected I,J (e.g. 1,1)"
[[ $MISSION == *[[:cntrl:]]* ]] && die "--mission: no newlines or control characters"
[[ $GUESS_AFTER =~ ^[0-9]+(\.[0-9]+)?$ ]] || die "--guess-after: a number of seconds, e.g. 30"
[[ $GUESS_AFTER == *.* ]] || GUESS_AFTER="$GUESS_AFTER.0"     # a double parameter: ROS refuses an integer
[[ $TASKS == /* ]] || TASKS="$PWD/$TASKS"
if [ $VISION = 1 ]; then
    if [ -z "$PIN" ] && [ -n "${GROUP_PIN:-}" ]; then PIN=$GROUP_PIN; fi
    if [ -z "$PIN" ] && [ $DRY = 0 ]; then
        [ -t 0 ] || die "no group pin given (second argument)"
        read -r -s -p "group pin (group06_XXXX, not echoed): " PIN; echo
    fi
    [ -z "$PIN" ] && [ $DRY = 1 ] && PIN=group00_DRYR        # dry run without a pin: a placeholder
    [[ $PIN =~ $GROUP_RE ]] || die "group pin does not look like group##_XXXX (4 letters/digits)"
elif [ -n "$PIN" ]; then
    [[ $PIN =~ $GROUP_RE ]] || die "group pin does not look like group##_XXXX (4 letters/digits)"
fi

# ---------------------------------------------------------------- checks
HARD=0 SOFT=0
ok()   { printf '  ok    %-26s %s\n' "$1" "$2"; }
fail() { printf '  FAIL  %-26s %s\n' "$1" "$2"; SOFT=$((SOFT + 1)); }
hard() { printf '  FAIL  %-26s %s  [cannot be overridden]\n' "$1" "$2"; HARD=$((HARD + 1)); }
skip() { printf '  skip  %-26s %s\n' "$1" "$2"; }
note() { printf '  note  %-26s %s\n' "$1" "$2"; }
REMOTE=1; [ "${RUN_SKIP_REMOTE_CHECKS:-0}" = 1 ] && REMOTE=0

# what `type NAME` prints in an interactive shell (~/.bashrc loaded), only the lines after a marker
alias_text() { bash -ic "echo __alias_check__; type $1" 2>/dev/null </dev/null | sed -n '/^__alias_check__$/,$p' | tail -n +2; }

echo "=========== run $RUN: checks ==========="
t=$(alias_text lite3_manual)
if [ -z "$t" ]; then
    hard "lite3_manual alias" "not defined in ~/.bashrc: the emergency stop is missing"
elif [ "$(printf '%s\n' "$t" | wc -l)" -ne 1 ] || [[ $t != *"--once'" ]]; then
    hard "lite3_manual alias" "does not end in --once' (missing newline in ~/.bashrc?): ...${t: -60}"
elif [[ $t != *aliased* || $t != */simple_cmd* ]]; then
    hard "lite3_manual alias" "is not a /simple_cmd alias: $t"
else
    ok "lite3_manual alias" "ends in --once'"
fi
t=$(alias_text lite3_auto)
if [ "$(printf '%s\n' "$t" | wc -l)" -eq 1 ] && [[ $t == *aliased*/simple_cmd*"--once'" ]]; then
    ok "lite3_auto alias" "ends in --once'"
else
    fail "lite3_auto alias" "missing or broken in ~/.bashrc: ${t:-not defined}"
fi

if ! command -v tmux >/dev/null 2>&1; then
    hard "tmux" "not installed"
else
    v=$(command tmux -V 2>/dev/null | sed 's/^tmux //')
    if [[ $v =~ ^([0-9]+)\.([0-9]+) ]] && { [ "${BASH_REMATCH[1]}" -gt 3 ] || \
        { [ "${BASH_REMATCH[1]}" -eq 3 ] && [ "${BASH_REMATCH[2]}" -ge 1 ]; }; }; then
        ok "tmux" "$v"
    else
        fail "tmux" "version '$v': 3.1 or newer needed for the pane sizes"
    fi
    if tm has-session -t "=$SESSION" 2>/dev/null; then
        hard "tmux session '$SESSION'" "already open: stop_run.sh (or tmux attach -t $SESSION)"
    else
        ok "tmux session '$SESSION'" "not open yet"
    fi
fi

if [ $REMOTE = 1 ]; then
    if command tmux has-session -t "=cv" 2>/dev/null; then
        fail "teammate vision (tmux cv)" "session 'cv' is open (start_cv.sh): tmux kill-session -t cv"
    else
        ok "teammate vision (tmux cv)" "no session 'cv'"
    fi
    nodes=$(timeout 25 bash -c "{ $ENV_LINE ; } >/dev/null 2>&1 || exit 97; ros2 node list" 2>/dev/null)
    rc=$?
    if [ $rc -ne 0 ]; then
        fail "ROS nodes" "ros2 node list failed (exit $rc: 97 = the source line failed, 124 = timeout)"
    else
        v=$(printf '%s\n' "$nodes" | grep -E "scene_node|cv_findings|task_reporter|people_detector" | tr '\n' ' ')
        if [ -n "$v" ]; then fail "other vision nodes" "already running: $v"; else ok "other vision nodes" "none running"; fi
        v=$(printf '%s\n' "$nodes" | grep -E "tile_executor|bt_runner" | tr '\n' ' ')
        if [ -n "$v" ]; then fail "earlier tile run" "still running: $v"; else ok "earlier tile run" "none running"; fi
    fi
    if [ -f "$WS/install/setup.bash" ]; then
        d=$(head -n 1 "$WS/DEPLOYED" 2>/dev/null)
        ok "$WS_SHOW built" "${d:-commit unknown ($WS_SHOW/DEPLOYED missing: copied by hand?)}"
    else
        fail "$WS_SHOW built" "no $WS_SHOW/install/setup.bash (RUN_WS=<your workspace>; deploy.sh on the laptop)"
    fi
    # 20 Nov: the panes must run lite3_bt from RUN_WS (an older one in ~/korea_gt or ~/ws_tiles failed
    # with "Node not recognized: WaitForTileGrid"), and its bt_runner must be built from the source there.
    pfx=$(timeout 25 bash -c "{ $ENV_LINE ; } >/dev/null 2>&1 || exit 97; ros2 pkg prefix lite3_bt" 2>/dev/null)
    if [ "$pfx" != "$WS/install/lite3_bt" ]; then
        fail "lite3_bt from $WS_SHOW" "the panes would run ${pfx:-no lite3_bt at all} (RUN_WS=<workspace>; with RUN_ENV, source that workspace last)"
    else
        src="$WS/src/lite3_bt/src/bt_runner.cpp"
        bin="$pfx/lib/lite3_bt/bt_runner"
        if [ ! -f "$bin" ] || [ ! -f "$src" ]; then
            fail "bt_runner up to date" "missing $bin or $src"
        else
            missing=""
            for n in $(grep -oE 'registerNodeType<[^>]+>\("[A-Za-z0-9_]+"' "$src" | sed -E 's/.*\("//; s/"$//'); do
                grep -qaF "$n" "$bin" || missing="$missing $n"
            done
            if [ -n "$missing" ]; then
                fail "bt_runner up to date" "it lacks:$missing (older than its source: cd $WS_SHOW && colcon build --packages-select lite3_bt)"
            else
                ok "bt_runner up to date" "$WS_SHOW: knows every box its source registers"
            fi
        fi
    fi
else
    skip "robot checks" "RUN_SKIP_REMOTE_CHECKS=1 (cv session, ROS nodes, $WS_SHOW, OpenCV, VLM)"
fi

if [ $VISION = 1 ]; then
    if [ $REMOTE = 1 ]; then
        zx=$("$VENV/bin/python" -c "import cv2, zxingcpp; print('zxing ok', cv2.__version__)" 2>&1)
        out=$("$VENV/bin/python" -c "import cv2, numpy as np; print('opencv', cv2.__version__); print(cv2.QRCodeDetector().detectAndDecode(np.zeros((64,64,3), np.uint8))[0] == '')" 2>&1)
        ver=$(printf '%s\n' "$out" | sed -n 's/^opencv //p' | head -n 1)
        if [ ! -x "$VENV/bin/python" ]; then
            fail "QR decoder" "no $VENV/bin/python (make ~/tiles_venv: tools/run/README.md)"
        elif printf '%s\n' "$zx" | grep -q '^zxing ok'; then
            ok "QR decoder" "zxing-cpp + opencv $(printf '%s' "$zx" | sed -n 's/^zxing ok //p') in $VENV"
        elif printf '%s\n' "$out" | grep -q QUIRC; then
            fail "QR decoder" "no zxing-cpp, and opencv built without QUIRC: no QR codes"
        elif [ -n "$ver" ] && printf '%s\n' "$out" | grep -qx True; then
            ok "QR decoder" "opencv $ver in $VENV (no zxing-cpp: fewer codes read)"
        else
            fail "QR decoder" "$(printf '%s' "$out" | tail -n 1)"
        fi
        # the robot body's camera (QR codes, one short grab per room photo): a warning only, the run
        # works without it. The check's own process opens it for one frame and exits (closed).
        b=""
        [ $BODY = 1 ] && b=$(timeout 10 "$VENV/bin/python" -c "import cv2; c=cv2.VideoCapture('$BODY_URL', cv2.CAP_FFMPEG); ok=c.isOpened() and c.read()[0]; print('body', ok)" 2>/dev/null | tail -n 1)
        if [ $BODY = 0 ]; then
            ok "body camera" "off (--no-body-camera): QR codes from the colour camera only"
        elif [ "$b" = "body True" ]; then
            ok "body camera" "$BODY_URL gives frames (opened only for ~1-2 s per room photo)"
        else
            note "body camera" "$BODY_URL: no frames (QR codes from the colour camera only)"
        fi
        h=$(curl -s -m 3 "$VLM_URL" 2>/dev/null)
        if printf '%s' "$h" | grep -qE '"status" *: *"ok"'; then
            ok "VLM server" "$VLM_URL ok"
        else
            fail "VLM server" "$VLM_URL: ${h:-no answer in 3 s (server down or not on the 198.51.100.x net)}"
        fi
    fi
    if [ ! -f "$TASKS" ]; then
        fail "tasks file" "$TASKS does not exist (--tasks FILE)"
    elif out=$(python3 -c 'import json, sys; d = json.load(open(sys.argv[1])); print(type(d).__name__, len(d))' "$TASKS" 2>&1); then
        ok "tasks file" "$TASKS (valid JSON: $out)"
        # 23 Nov: V6's ~/tasks_V6.json had the old numbering (M02 survivor, M03 qr); every survivor and QR
        # report was rejected all day ('Invalid task_id/task_type combination'). The reporter's own check
        # (report.check_tasks: booklet v6.2 ids, words, near / exclude) now runs here and stops the start.
        if [ $REMOTE = 1 ]; then
            chk=$(timeout 30 bash -c "{ $ENV_LINE ; } >/dev/null 2>&1 || exit 97; python3 -m lite3_course.report $(printf '%q' "$TASKS")" 2>&1)
            rc=$?
            errs=$(printf '%s\n' "$chk" | grep '^ERROR' | sed 's/^ERROR  *//')
            if [ $rc -eq 0 ]; then
                n=$(printf '%s\n' "$chk" | grep -c '^FIXED')
                ok "tasks file check" "booklet v6.2 ids and words$([ "$n" -gt 0 ] && echo ", $n word(s) tidied (python3 -m lite3_course.report $TASKS)")"
            elif [ -n "$errs" ]; then
                fail "tasks file check" "$(printf '%s' "$errs" | head -n 3 | tr '\n' ';' | sed 's/;$//') (all: python3 -m lite3_course.report $TASKS)"
            else
                note "tasks file check" "not run (exit $rc: 97 = the source line failed, 124 = timeout)"
            fi
        fi
    else
        fail "tasks file" "$TASKS is not valid JSON: $(printf '%s' "$out" | tail -n 1)"
    fi
    [ -n "$MISSION" ] && note "mission" "$MISSION" || note "mission" "none given (--mission \"...\")"
    [ $POST = 1 ] && note "task_reporter" "POST: reports WILL be sent to the server" || note "task_reporter" "dry run (--post to really send)"
    [ $GUESS = 1 ] && note "best guesses" "for tasks with no finding, from ${GUESS_AFTER} s (--no-guess: off)" || note "best guesses" "off"
else
    skip "vision checks" "--no-vision"
fi

# 22 Nov (F1-F7): the curtain detector was started by hand in a spare window; forgotten or named
# for another run, curtains read as walls ('NO CURTAIN DETECTOR') or its files were lost.
if [ $DETECTOR = 1 ]; then
    if [ ! -f "$DVENV/bin/activate" ]; then
        fail "curtain detector" "no venv $DVENV (RUN_DETECTOR_VENV, or --no-detector)"
    elif [ ! -e "$DMODEL" ]; then
        fail "curtain detector" "no model $DMODEL (RUN_DETECTOR_MODEL, or --no-detector)"
    elif [ $REMOTE = 1 ]; then
        if out=$(timeout 60 "$DVENV/bin/python" -c "import ultralytics, openvino" 2>&1); then
            ok "curtain detector" "$DVENV (ultralytics, openvino), $DMODEL"
        else
            fail "curtain detector" "$DVENV: $(printf '%s' "$out" | tail -n 1)"
        fi
    else
        ok "curtain detector" "$DVENV, $DMODEL (imports not checked)"
    fi
else
    note "curtain detector" "off (--no-detector): curtains read as walls"
fi

free_kb=$(df -Pk "$HOME" 2>/dev/null | awk 'NR == 2 {print $4}')
if [ -z "$free_kb" ]; then
    fail "free disk" "df failed"
elif [ "$free_kb" -lt $((MIN_FREE_GB * 1024 * 1024)) ]; then
    fail "free disk" "$((free_kb / 1024 / 1024)) GB free (< $MIN_FREE_GB GB), bags are 1-4 GB: fetch.sh and delete old runs"
else
    ok "free disk" "$((free_kb / 1024 / 1024)) GB free"
fi
used=""
for f in "tiles_$RUN" "t1_$RUN.log" "bt_$RUN.log" "vision_$RUN.log" "cvf_$RUN.log" "rep_$RUN.log" \
    "scene_log_$RUN" "findings_$RUN.csv" "task_reports_$RUN.jsonl" "vlm_queries_$RUN.jsonl" "mon_$RUN.jsonl" \
    "detector_$RUN.log" "survivor_$RUN"; do
    [ -e "$HOME/$f" ] && used="$used ~/$f"
done
if [ -n "$used" ]; then
    fail "run name $RUN unused" "already there:$used (ros2 bag record fails on an existing folder: another name)"
else
    ok "run name $RUN unused" "no ~/tiles_$RUN, no logs"
fi
note "curtain_last" "$CURTAIN"
note "arena" "$ARENA"
if [ -n "${RUN_ENV:-}" ]; then
    note "workspace" "$WS_SHOW (RUN_WS) checked; the panes use RUN_ENV as given"
else
    note "workspace" "$WS_SHOW (RUN_WS): sourced last in every pane"
fi

if [ $HARD -gt 0 ]; then
    echo; echo "start_run: $HARD safety check(s) failed: nothing opened (--force does not override these)"; exit 1
fi
if [ $SOFT -gt 0 ] && [ $FORCE = 0 ]; then
    echo; echo "start_run: $SOFT check(s) failed: nothing opened (fix them, or --force)"; exit 1
fi
[ $SOFT -gt 0 ] && { echo; echo "start_run: $SOFT check(s) failed, opening anyway (--force)"; }

# ---------------------------------------------------------------- pane commands
q() { printf '%q' "$1"; }
NAV_KEYS='room photo|MISSION|exit curtain|curtain|KIND|SIDE over|CROSS 1|CLIMB|climb_stairs|centred|WALK|TURN|stopped|SLIP|finish the step|walk back|back where|odometry is jumping|let go|flat gait|EXPLORE'
VIS_KEYS='room_entered|QR:|cv_findings\]|task_reporter\]|dropped|no_image|server down|invalid|WARN|ERROR'
# a banner whose text is not in the typed command itself, so wait_ready sees it only once it ran
banner() { printf "printf '\\\\n=== %%s ===\\\\n%%s\\\\n\\\\n' %s %s" "$(q "$1")" "$(q "$2")"; }

C_STOP_PREP="$ENV_LINE && clear && $(banner 'EMERGENCY STOP' '1) Press Enter now: lite3_auto.  2) Then type lite3_manual and leave it un-entered.  EMERGENCY: Enter here.')"
C_STOP_TYPED="lite3_auto"
# 19 Nov V9: the body camera's grab (open + ~1 s, closed within 2.3 s, scene_node body_max_s) while
# the robot stands still: hold 2.5 s per room photo then (default 1.0 s)
# 20 Nov: the colour camera is subscribed only at the photo too (scene_node camera_on_demand): the
# 2.5 s hold covers its first frames, with or without the body camera
# 21 Nov V52 / V53: the body camera may take up to 2.5 s to open and closes within 3.0 s: hold 3.0 s
photo_arg=""; [ $VISION = 1 ] && photo_arg=" room_photo_s:=3.0"
body_arg=" -p body_camera_url:=none"; [ $BODY = 1 ] && body_arg=" -p $(q "body_camera_url:=$BODY_URL")"
launch_extra=""; [ -n "$LAUNCH_ARGS" ] && launch_extra=" $LAUNCH_ARGS"
C_T1="$ENV_LINE && clear && ros2 launch lite3_tiles tiles.launch.py stairs_ai:=$STAIRS_AI fastlio_restart:=$FL_RESTART $(q "curtain_last:=$CURTAIN") $(q "arena:=${ARENA/none/}")$photo_arg$launch_extra 2>&1 | tee -i ~/t1_$RUN.log"
bag_full=""; [ $FULL_BAG = 1 ] && bag_full=" full"
C_BAG="$ENV_LINE && clear && bash $(q "$HERE/preflight_bag.sh") $RUN$bag_full"
C_KEYS="clear && tail -F ~/t1_$RUN.log 2>/dev/null | grep --line-buffered -E '$NAV_KEYS'"
# 22 Nov (teleop at a penalty): Ctrl-c in TREE stops the robot and keeps T1 (the map, the run);
# drive it by hand, lite3_auto, then Up + Enter here resumes from where it stands. The log is
# emptied once here and each run of the tree appends to it (tee -a), so a resume keeps the first.
C_TREE_PREP="$ENV_LINE && clear && : > ~/bt_$RUN.log && $(banner 'TREE' 'Enter below STARTS THE RUN (first, in STOP: lite3_auto entered, lite3_manual typed). RESUME after a stop: Ctrl-c here, teleop, lite3_auto, then Up + Enter here (same map; never stop_run.sh for this).')"
# 23 Nov: the IMU relay (tiles.launch.py imu_relay, on unless --launch says imu_relay:=false):
# the tree's IMU check reads the relayed /imu/data_full, not the course bridge's copy
imu_remap=" -r /imu/data:=/imu/data_full"; case "$LAUNCH_ARGS" in *imu_relay:=false*) imu_remap="";; esac
C_TREE_TYPED="ros2 run lite3_bt bt_runner --ros-args -p tree:=\$(ros2 pkg prefix lite3_bt)/share/lite3_bt/trees/tiles_course.xml$imu_remap 2>&1 | tee -ia ~/bt_$RUN.log"
if [ -n "$GOAL" ]; then   # a single goal for tile_executor (a routine test), no course tree
    # (22 Nov R6t: sent only once the tile executor listens; send_goal.sh)
    C_TREE_TYPED="bash $(q "$HERE/send_goal.sh") $(q "goal ${GOAL/,/ }") 2>&1 | tee -ia ~/bt_$RUN.log"
fi
mission_args=""
if [ -n "$MISSION" ]; then
    # YAML single quotes: the ROS parameter stays a string whatever the words (yes, 12, a: b)
    mission_args=" -p $(q "mission:='${MISSION//\'/\'\'}'")"
fi
# 21 Nov V50: fetch.sh V49 deleted the shared ~/scene_log while V50 ran, and V52's ~/task_reports.jsonl
# still held V50's report: each vision node writes the run's own files (lite3_course/run_files.py)
# (YAML single quotes: a run named 53 or true stays a string parameter)
run_arg=" -p $(q "run:='$RUN'")"
# 23 Nov (F32-F34, the IMU starved): scene_node's OpenCV / numpy one thread each, at nice 5
C_SCENE="$ENV_LINE && clear && source $(q "$VENV/bin/activate") && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 5 python3 -c \"from lite3_course.scene_node import main; main()\" --ros-args -p \"group:=\${GROUP_PIN:?no pin in this shell}\"$mission_args$body_arg$run_arg 2>&1 | tee -i ~/vision_$RUN.log"
C_CVF="$ENV_LINE && clear && ros2 run lite3_course cv_findings --ros-args$run_arg 2>&1 | tee -i ~/cvf_$RUN.log"
post_arg=""; [ $POST = 1 ] && post_arg=" -p post:=true"
if [ $GUESS = 1 ]; then post_arg+=" -p guess_after_s:=$GUESS_AFTER"; else post_arg+=" -p guess:=false"; fi
C_REP="$ENV_LINE && clear && ros2 run lite3_course task_reporter --ros-args -p \"group_id:=\${GROUP_PIN:?no pin in this shell}\" -p $(q "tasks_file:=$TASKS")$post_arg$run_arg 2>&1 | tee -i ~/rep_$RUN.log"
C_DET="$ENV_LINE && clear && source $(q "$DVENV/bin/activate") && python3 -m lite3_tiles.survivor_live $(q "$DMODEL") --cores 0-3 --nice 10 --max-wait 3 --debug-save --save ~/survivor_$RUN 2>&1 | tee -i ~/detector_$RUN.log"
# 23 Nov: the 4th pane is mission_monitor (every VLM query and, per task, the report that counts,
# live; every event in ~/mon_<RUN>.jsonl). RUN_WATCH=logs: the old filter of the three logs instead.
if [ "${RUN_WATCH:-monitor}" = logs ]; then
    C_VWATCH="clear && tail -F ~/vision_$RUN.log ~/cvf_$RUN.log ~/rep_$RUN.log 2>/dev/null | grep --line-buffered -E '$VIS_KEYS'"
    VWATCH_TITLE="vision watch (filtered logs)"
else
    C_VWATCH="$ENV_LINE && clear && ros2 run lite3_course mission_monitor --ros-args -p $(q "tasks_file:=$TASKS") -p $(q "log_file:=$HOME/mon_$RUN.jsonl")"
    VWATCH_TITLE="mission monitor (VLM queries + tasks sent)"
fi
REP_TITLE="task_reporter (dry run)"; [ $POST = 1 ] && REP_TITLE="task_reporter (POSTING)"

if [ $DRY = 1 ]; then
    echo; echo "=========== pane commands (dry run, nothing opened) ==========="
    printf '[nav] STOP, runs:        %s\n' "$C_STOP_PREP"
    printf '[nav] STOP, typed only:  %s\n' "$C_STOP_TYPED"
    printf '[nav] T1 launch:         %s\n' "$C_T1"
    printf '[nav] preflight + bag:   %s\n' "$C_BAG"
    printf '[nav] key lines:         %s\n' "$C_KEYS"
    printf '[nav] TREE, runs:        %s\n' "$C_TREE_PREP"
    printf '[nav] TREE, typed only:  %s\n' "$C_TREE_TYPED"
    if [ $VISION = 1 ]; then
        printf '[vision] scene_node:     %s\n' "$C_SCENE"
        printf '[vision] cv_findings:    %s\n' "$C_CVF"
        printf '[vision] %s: %s\n' "$REP_TITLE" "$C_REP"
        printf '[vision] vision watch:   %s\n' "$C_VWATCH"
    fi
    [ $DETECTOR = 1 ] && printf '[detector] detector:    %s\n' "$C_DET"
    exit 0
fi

# ---------------------------------------------------------------- the session
shell_args=(); [ -n "${RUN_PANE_SHELL:-}" ] && shell_args=("$RUN_PANE_SHELL")
pane_new()   { tm new-session -d -s "$SESSION" -n nav -x 240 -y 64 -P -F '#{pane_id}' "${shell_args[@]}"; }
pane_split() { tm split-window "$1" -t "$2" -l "$3" -P -F '#{pane_id}' "${shell_args[@]}"; }
send_line()  { tm send-keys -t "$1" -l -- "$2" && tm send-keys -t "$1" Enter; }
type_only()  { tm send-keys -t "$1" -l -- "$2"; }
wait_ready() {
    local i
    for i in $(seq 1 60); do
        tm capture-pane -p -t "$1" 2>/dev/null | grep -qF "=== $2 ===" && { sleep 0.3; return 0; }
        sleep 0.5
    done
    echo "start_run: warning: the $2 pane did not come up in 30 s (did the source line fail?)" >&2
    return 1
}

echo; echo "opening tmux session '$SESSION' (run $RUN)"
STOP=$(pane_new) || die "tmux new-session failed"
tm set-environment -t "$SESSION" RUN_NAME "$RUN"
T1=$(pane_split -h "$STOP" 62%)
TREE=$(pane_split -v "$STOP" 70%)
BAG=$(pane_split -v "$T1" 67%)
KEYS=$(pane_split -v "$BAG" 50%)
[ -n "$T1" ] && [ -n "$TREE" ] && [ -n "$BAG" ] && [ -n "$KEYS" ] || die "tmux split-window failed"

FMT='#{?#{==:#{pane_title},STOP},#[fg=white]#[bg=red]#[bold] STOP: EMERGENCY - lite3_manual + Enter here #[default], #{pane_index} #{pane_title} }'
tm set-option -t "$SESSION" mouse on >/dev/null
win_opts() {
    tm set-window-option -t "$SESSION:$1" pane-border-status top >/dev/null
    tm set-window-option -t "$SESSION:$1" pane-border-format "$FMT" >/dev/null
    tm set-window-option -t "$SESSION:$1" automatic-rename off >/dev/null
}
win_opts nav
tm select-pane -t "$STOP" -T STOP
tm select-pane -t "$T1" -T "T1 launch"
tm select-pane -t "$BAG" -T "preflight + bag"
tm select-pane -t "$KEYS" -T "key lines (t1 log)"
tm select-pane -t "$TREE" -T "TREE (Enter = start the run)"
tm set-option -p -t "$STOP" window-style 'bg=colour52' >/dev/null 2>&1 || true   # dark red (tmux 3.0+)

send_line "$STOP" "$C_STOP_PREP"
send_line "$T1" "$C_T1"
send_line "$BAG" "$C_BAG"
send_line "$KEYS" "$C_KEYS"
send_line "$TREE" "$C_TREE_PREP"
tm set-environment -t "$SESSION" RUN_PANE_STOP "$STOP"
tm set-environment -t "$SESSION" RUN_PANE_T1 "$T1"
tm set-environment -t "$SESSION" RUN_PANE_BAG "$BAG"
tm set-environment -t "$SESSION" RUN_PANE_KEYS "$KEYS"
tm set-environment -t "$SESSION" RUN_PANE_TREE "$TREE"

if [ $VISION = 1 ]; then
    tm set-environment -t "$SESSION" GROUP_PIN "$PIN"      # memory only: new panes inherit it
    SCENE=$(tm new-window -d -t "$SESSION:" -n vision -P -F '#{pane_id}' "${shell_args[@]}")
    CVF=$(tm split-window -h -t "$SCENE" -P -F '#{pane_id}' "${shell_args[@]}")
    REP=$(tm split-window -v -t "$CVF" -P -F '#{pane_id}' "${shell_args[@]}")
    VWATCH=$(tm split-window -v -t "$REP" -P -F '#{pane_id}' "${shell_args[@]}")
    [ -n "$SCENE" ] && [ -n "$CVF" ] && [ -n "$REP" ] && [ -n "$VWATCH" ] || die "tmux vision window failed"
    tm select-layout -t "$SESSION:vision" tiled >/dev/null
    win_opts vision
    tm select-pane -t "$SCENE" -T scene_node
    tm select-pane -t "$CVF" -T cv_findings
    tm select-pane -t "$REP" -T "$REP_TITLE"
    tm select-pane -t "$VWATCH" -T "$VWATCH_TITLE"
    send_line "$SCENE" "$C_SCENE"
    send_line "$CVF" "$C_CVF"
    send_line "$REP" "$C_REP"
    send_line "$VWATCH" "$C_VWATCH"
    tm set-environment -t "$SESSION" RUN_PANE_SCENE "$SCENE"
    tm set-environment -t "$SESSION" RUN_PANE_CVF "$CVF"
    tm set-environment -t "$SESSION" RUN_PANE_REP "$REP"
    tm set-environment -t "$SESSION" RUN_PANE_VWATCH "$VWATCH"
fi
if [ $DETECTOR = 1 ]; then
    # started now: it is ready in ~10 s, before the TREE Enter (the mission takes the curtain
    # checks only if the detector answers when it starts)
    DET=$(tm new-window -d -t "$SESSION:" -n detector -P -F '#{pane_id}' "${shell_args[@]}")
    [ -n "$DET" ] || die "tmux detector window failed"
    win_opts detector
    tm select-pane -t "$DET" -T "curtain detector (wait for 'ready' before TREE Enter)"
    send_line "$DET" "$C_DET"
    tm set-environment -t "$SESSION" RUN_PANE_DET "$DET"
fi
PIN=""

# typed, not entered: only once each shell has loaded the environment (typed-ahead text is lost or
# doubled while a shell is still starting)
wait_ready "$STOP" "EMERGENCY STOP" && type_only "$STOP" "$C_STOP_TYPED"
wait_ready "$TREE" "TREE" && type_only "$TREE" "$C_TREE_TYPED"
tm select-window -t "$SESSION:nav"
tm select-pane -t "$STOP"

echo "session '$SESSION' open: window nav (STOP, T1, preflight + bag, key lines, TREE)$([ $VISION = 1 ] && echo ', window vision')$([ $DETECTOR = 1 ] && echo ', window detector')"
echo "  in STOP: Enter (lite3_auto), then type lite3_manual and leave it.  TREE pane: Enter starts the run."
echo "  windows: click the tab at the bottom, or Ctrl-b n.  Detach: Ctrl-b d.  Stop: bash $HERE/stop_run.sh"
if [ $DETACH = 0 ]; then
    if [ -n "${TMUX:-}" ]; then tm switch-client -t "$SESSION"; else tm attach -t "$SESSION"; fi
fi
