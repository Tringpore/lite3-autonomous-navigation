#!/usr/bin/env bash
# fetch.sh against a pretend robot: fake ssh / scp / tmux on PATH, the robot's home a temp folder.
#
#   bash laptop_tools/run/test_fetch.sh       # prints PASS / FAIL per check, exit 1 on any FAIL
#
# 21 Nov V50: a fetch deleted the live run's ~/scene_log; a run without a bag got nothing copied.

set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
FETCH="$HERE/fetch.sh"
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
BIN="$T/bin"
mkdir -p "$BIN"
export FAKE_ROBOT="$T/robot"

# ssh [-o X]... HOST CMD...: CMD in bash with HOME = the pretend robot's home
cat > "$BIN/ssh" <<'EOF'
#!/usr/bin/env bash
[ "${FAKE_SSH_FAIL:-0}" = 1 ] && { echo "ssh: connect: timed out" >&2; exit 255; }
while [ $# -gt 0 ]; do case "$1" in -o) shift 2 ;; -*) shift ;; *) break ;; esac; done
shift                                   # the host
cd "$FAKE_ROBOT" && HOME="$FAKE_ROBOT" bash -c "$*"
EOF
# scp [-o X] [-r] HOST:~/SRC DST: cp -r from the pretend robot's home
cat > "$BIN/scp" <<'EOF'
#!/usr/bin/env bash
args=()
while [ $# -gt 0 ]; do case "$1" in -o) shift 2 ;; -r) shift ;; *) args+=("$1"); shift ;; esac; done
dst=${args[-1]}
for s in "${args[@]:0:${#args[@]}-1}"; do
    p=${s#*:}; p=${p#\~/}
    [ -n "${FAKE_SCP_FAIL:-}" ] && [ "$p" = "$FAKE_SCP_FAIL" ] && { echo "scp: $p: Connection lost" >&2; exit 1; }
    [ -e "$FAKE_ROBOT/$p" ] || { echo "scp: $p: No such file or directory" >&2; exit 1; }
    cp -r "$FAKE_ROBOT/$p" "$dst" || exit 1
done
EOF
# tmux show-environment -t =run RUN_NAME: the pretend open run (FAKE_LIVE_RUN)
cat > "$BIN/tmux" <<'EOF'
#!/usr/bin/env bash
[ -n "${FAKE_LIVE_RUN:-}" ] && [ "$1" = show-environment ] && { echo "RUN_NAME=$FAKE_LIVE_RUN"; exit 0; }
echo "no server running" >&2; exit 1
EOF
chmod +x "$BIN"/*
export PATH="$BIN:$PATH"

FAILS=0
check() {   # name, condition (eval'd)
    if eval "$2"; then echo "PASS  $1"; else echo "FAIL  $1"; FAILS=$((FAILS + 1)); fi
}
reset() {
    rm -rf "$FAKE_ROBOT" "$T/laptop"
    mkdir -p "$FAKE_ROBOT" "$T/laptop"
    unset FAKE_LIVE_RUN FAKE_SCP_FAIL FAKE_SSH_FAIL
}
run_logs() {   # a run's logs on the robot
    for l in t1 bt vision cvf rep; do echo "$l log of $1" > "$FAKE_ROBOT/${l}_$1.log"; done
}
fetch() {   # SHOW_OUT=1: print what fetch.sh says
    HOME="$T/laptop" bash "$FETCH" "$@" > "$T/out" 2>&1; echo $? > "$T/rc"
    [ -z "${SHOW_OUT:-}" ] || sed 's/^/    | /' "$T/out"
}
L="$T/laptop/bags"
Rb="$FAKE_ROBOT"

# 1. a new-style run while the next one is open: only V53's files are copied and deleted
reset
run_logs V53
mkdir -p "$Rb/tiles_V53" "$Rb/scene_log_V53" "$Rb/scene_log_V54" "$Rb/scene_log"
echo meta > "$Rb/tiles_V53/metadata.yaml"
echo jpg > "$Rb/scene_log_V53/063752_001_room_entered_centre.jpg"
echo live > "$Rb/scene_log_V54/063900_001_room_entered_centre.jpg"
echo old > "$Rb/scene_log/old.jpg"
echo "id,kind" > "$Rb/findings_V53.csv"
echo "id,kind" > "$Rb/findings_V54.csv"
echo '{"t": 1}' > "$Rb/task_reports_V53.jsonl"
echo '{"t": 2}' > "$Rb/task_reports_V54.jsonl"
echo "id,kind" > "$Rb/findings_20261121_063613.csv"
echo "id,kind" > "$Rb/findings_20261121_070000.csv"
printf '%s\n' "[INFO] [1.0] [bt_runner]: findings: written to $Rb/findings_20261121_063613.csv" >> "$Rb/bt_V53.log"
export FAKE_LIVE_RUN=V54
fetch V53
check "1 exit 0" '[ "$(cat $T/rc)" = 0 ]'
check "1 bag and logs on the laptop" '[ -f $L/tiles_V53/metadata.yaml ] && [ -f $L/t1_V53.log ] && [ -f $L/rep_V53.log ]'
check "1 photos to vision_V53/scene_log" '[ -f $L/vision_V53/scene_log/063752_001_room_entered_centre.jpg ]'
check "1 findings + reports" '[ -f $L/vision_V53/findings_V53.csv ] && [ -f $L/vision_V53/task_reports.jsonl ]'
check "1 the bt CSV its log names" '[ -f $L/vision_V53/findings_20261121_063613.csv ] && [ ! -e $L/vision_V53/findings_20261121_070000.csv ]'
check "1 V53 deleted on the robot" '[ ! -e $Rb/tiles_V53 ] && [ ! -e $Rb/scene_log_V53 ] && [ ! -e $Rb/bt_V53.log ] && [ ! -e $Rb/findings_V53.csv ] && [ ! -e $Rb/findings_20261121_063613.csv ]'
check "1 the open run V54 untouched" '[ -f $Rb/scene_log_V54/063900_001_room_entered_centre.jpg ] && [ -f $Rb/findings_V54.csv ] && [ -f $Rb/task_reports_V54.jsonl ]'
check "1 shared + other CSVs untouched" '[ -f $Rb/scene_log/old.jpg ] && [ -f $Rb/findings_20261121_070000.csv ]'

# 1b. the curtain detector's log and photos (start_run.sh's detector window, 22 Nov)
reset
run_logs F9
mkdir -p "$Rb/tiles_F9" "$Rb/survivor_F9"; echo meta > "$Rb/tiles_F9/metadata.yaml"
echo d > "$Rb/detector_F9.log"; echo j > "$Rb/survivor_F9/none_00000.jpg"
echo other > "$Rb/detector_F1.log"
fetch F9
check "1b detector log + photos copied" '[ -f $L/detector_F9.log ] && [ -f $L/survivor_F9/none_00000.jpg ]'
check "1b ... deleted, another run's kept" '[ ! -e $Rb/detector_F9.log ] && [ ! -e $Rb/survivor_F9 ] && [ -f $Rb/detector_F1.log ]'

# 2. V50: no bag. The logs and vision files are copied and deleted anyway, and it says so
reset
run_logs V50
mkdir -p "$Rb/scene_log_V50"; echo j > "$Rb/scene_log_V50/a.jpg"
echo r > "$Rb/task_reports_V50.jsonl"
fetch V50
check "2 exit 0 without a bag" '[ "$(cat $T/rc)" = 0 ]'
check "2 says there is no bag" 'grep -q "no bag ~/tiles_V50" $T/out'
check "2 logs + photos copied" '[ -f $L/cvf_V50.log ] && [ -f $L/vision_V50/scene_log/a.jpg ] && [ -f $L/vision_V50/task_reports.jsonl ]'
check "2 deleted on the robot" '[ -z "$(ls -A $Rb)" ]'

# 3. one copy fails: the others are copied and deleted, that one stays on the robot, exit 1
reset
run_logs V55
mkdir -p "$Rb/tiles_V55" "$Rb/scene_log_V55"; echo j > "$Rb/scene_log_V55/a.jpg"
export FAKE_SCP_FAIL=scene_log_V55
fetch V55
check "3 exit 1" '[ "$(cat $T/rc)" = 1 ]'
check "3 the failed one kept on the robot" '[ -f $Rb/scene_log_V55/a.jpg ]'
check "3 the rest copied and deleted" '[ -f $L/t1_V55.log ] && [ ! -e $Rb/t1_V55.log ] && [ ! -e $Rb/tiles_V55 ]'
unset FAKE_SCP_FAIL
fetch V55
check "3 a second fetch takes the rest" '[ "$(cat $T/rc)" = 0 ] && [ -f $L/vision_V55/scene_log/a.jpg ] && [ ! -e $Rb/scene_log_V55 ]'

# 4. the run still open: nothing at all
reset
run_logs V56; mkdir -p "$Rb/scene_log_V56"
export FAKE_LIVE_RUN=V56
fetch V56
check "4 refused while open" '[ "$(cat $T/rc)" = 1 ] && grep -q "still open" $T/out'
check "4 nothing copied or deleted" '[ ! -e $L/t1_V56.log ] && [ -f $Rb/t1_V56.log ] && [ -d $Rb/scene_log_V56 ]'

# 5. an old-style run (shared names): taken when no run is open, left alone when one is
reset
run_logs V40
mkdir -p "$Rb/tiles_V40" "$Rb/scene_log"; echo j > "$Rb/scene_log/b.jpg"
echo r > "$Rb/task_reports.jsonl"
echo "id" > "$Rb/findings_20261119_010203.csv"
printf '%s\n' "[INFO] [bt_runner]: findings: written to $Rb/findings_20261119_010203.csv" >> "$Rb/bt_V40.log"
export FAKE_LIVE_RUN=V41
fetch V40
check "5 open run: shared files left alone" '[ -f $Rb/scene_log/b.jpg ] && [ -f $Rb/task_reports.jsonl ] && grep -q "left alone" $T/out'
check "5 ... the rest taken" '[ -f $L/t1_V40.log ] && [ -f $L/vision_V40/findings_20261119_010203.csv ] && [ ! -e $Rb/tiles_V40 ]'
unset FAKE_LIVE_RUN
fetch V40
check "5 no run open: shared files taken" '[ "$(cat $T/rc)" = 0 ] && [ -f $L/vision_V40/scene_log/b.jpg ] && [ -f $L/vision_V40/task_reports.jsonl ]'
check "5 ... and deleted" '[ ! -e $Rb/scene_log ] && [ ! -e $Rb/task_reports.jsonl ]'

# 6. --no-vision: bag + t1 + bt only
reset
run_logs V57; mkdir -p "$Rb/tiles_V57" "$Rb/scene_log_V57"
fetch V57 --no-vision
check "6 --no-vision: bag, t1, bt" '[ "$(cat $T/rc)" = 0 ] && [ -d $L/tiles_V57 ] && [ -f $L/bt_V57.log ] && [ ! -e $L/vision_V57.log ]'
check "6 ... the vision files stay" '[ -f $Rb/vision_V57.log ] && [ -d $Rb/scene_log_V57 ]'

# 7. robot unreachable; a run with nothing; a bad name
reset
run_logs V58
export FAKE_SSH_FAIL=1
fetch V58
check "7 unreachable: exit 1, nothing deleted" '[ "$(cat $T/rc)" = 1 ] && [ -f $Rb/t1_V58.log ] && grep -q "cannot reach" $T/out'
unset FAKE_SSH_FAIL
fetch V99
check "7 nothing for the run: exit 1" '[ "$(cat $T/rc)" = 1 ] && grep -q "nothing for V99" $T/out'
fetch 'V5;rm'
check "7 a bad run name: usage" '[ "$(cat $T/rc)" = 2 ]'

[ $FAILS = 0 ] && echo "all fetch.sh checks passed" || { echo "$FAILS fetch.sh check(s) FAILED"; exit 1; }
