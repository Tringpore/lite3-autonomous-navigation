#!/usr/bin/env bash
# Stop the run that start_run.sh opened, in the safe order, then close the tmux session.
#
#   (from any workspace's copy, e.g. ~/ws_bt/src/...: it only talks to the tmux session, never to RUN_WS)
#   bash ~/ws_tiles/src/lite3_tiles/tools/run/stop_run.sh          # asks once before it starts
#   bash ~/ws_tiles/src/lite3_tiles/tools/run/stop_run.sh -y       # no question
#   bash ~/ws_tiles/src/lite3_tiles/tools/run/stop_run.sh --no-manual   # do not send lite3_manual at the end
#
# Order (Ctrl-C into each pane with tmux send-keys, waiting for each to be back at its shell):
#   1. TREE (bt_runner)   2. scene_node, cv_findings, task_reporter, the curtain detector   3. the bag: waits until
#   ros2 bag record has exited and ~/tiles_<RUN>/metadata.yaml exists   4. T1 launch   5. the log tails
#   6. only now the STOP pane: its line is cleared, lite3_manual is run there, then the session closes.
# If the bag did not close, the session stays open (closing it would cut the recorder off).
# Run it from any robot shell (a second ssh), or from a new tmux window in the session (Ctrl-b c).
# Testing: RUN_TMUX_SOCKET, RUN_SESSION as for start_run.sh; RUN_BAG_WAIT (s, default 180).

set -u
SESSION=${RUN_SESSION:-run}
SOCK=${RUN_TMUX_SOCKET:-}
BAG_WAIT=${RUN_BAG_WAIT:-180}
tm() { if [ -n "$SOCK" ]; then command tmux -L "$SOCK" "$@"; else command tmux "$@"; fi; }

YES=0 MANUAL=1
for a in "$@"; do
    case "$a" in
        -y|--yes) YES=1 ;;
        --no-manual) MANUAL=0 ;;
        -h|--help) sed -n '2,14p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "stop_run: unknown argument $a (see --help)" >&2; exit 2 ;;
    esac
done

tm has-session -t "=$SESSION" 2>/dev/null || { echo "stop_run: no tmux session '$SESSION'"; exit 1; }
getenv() { tm show-environment -t "$SESSION" "$1" 2>/dev/null | sed -n "s/^$1=//p"; }
RUN=$(getenv RUN_NAME)
[[ $RUN =~ ^[A-Za-z0-9_]+$ ]] || { echo "stop_run: session '$SESSION' has no RUN_NAME: not opened by start_run.sh?"; exit 1; }
P_STOP=$(getenv RUN_PANE_STOP) P_T1=$(getenv RUN_PANE_T1) P_BAG=$(getenv RUN_PANE_BAG)
P_KEYS=$(getenv RUN_PANE_KEYS) P_TREE=$(getenv RUN_PANE_TREE)
P_SCENE=$(getenv RUN_PANE_SCENE) P_CVF=$(getenv RUN_PANE_CVF) P_REP=$(getenv RUN_PANE_REP)
P_VWATCH=$(getenv RUN_PANE_VWATCH) P_DET=$(getenv RUN_PANE_DET)
SELF=${TMUX_PANE:-}
BAG="$HOME/tiles_$RUN"

if [ $YES = 0 ]; then
    read -r -p "stop run $RUN (tree, vision, bag, T1, then lite3_manual and close '$SESSION')? Enter = yes, Ctrl-C = no " _
fi

exists() { [ -n "$1" ] && tm display-message -p -t "$1" '#{pane_id}' >/dev/null 2>&1; }
idle() {   # the pane is back at its shell prompt: the shell owns the terminal's foreground again
    local pid st
    pid=$(tm display-message -p -t "$1" '#{pane_pid}' 2>/dev/null) || return 0     # pane gone
    st=$(sed 's/^.*) //' "/proc/$pid/stat" 2>/dev/null) || return 0                 # shell gone
    [ "$(printf '%s' "$st" | awk '{print $6}')" = "$pid" ]                           # tpgid == shell pid
}
ctrl_c() {   # pane, name
    if ! exists "$1"; then echo "  $2: no such pane, skipped"; return 1; fi
    if [ -n "$SELF" ] && [ "$1" = "$SELF" ]; then echo "  $2: this is the pane running stop_run, skipped"; return 1; fi
    tm send-keys -t "$1" C-c
    echo "  $2: Ctrl-C"
}
wait_idle() {   # pane, name, seconds
    local i
    exists "$1" || return 0
    for ((i = 0; i < $3 * 2; i++)); do idle "$1" && { echo "  $2: stopped"; return 0; }; sleep 0.5; done
    echo "  $2: still running after $3 s"
    return 1
}

echo "=========== stopping run $RUN ==========="
echo "1. tree"
ctrl_c "$P_TREE" TREE && { wait_idle "$P_TREE" TREE 20 || { ctrl_c "$P_TREE" TREE; wait_idle "$P_TREE" TREE 10; }; }

echo "2. vision"
for p in "$P_SCENE:scene_node" "$P_CVF:cv_findings" "$P_REP:task_reporter" "$P_DET:curtain detector"; do
    [ -n "${p%%:*}" ] || continue
    ctrl_c "${p%%:*}" "${p#*:}"
done
for p in "$P_SCENE:scene_node" "$P_CVF:cv_findings" "$P_REP:task_reporter" "$P_DET:curtain detector"; do
    [ -n "${p%%:*}" ] || continue
    wait_idle "${p%%:*}" "${p#*:}" 20 || { ctrl_c "${p%%:*}" "${p#*:}"; wait_idle "${p%%:*}" "${p#*:}" 10; }
done
[ -z "$P_SCENE" ] && echo "  no vision window"

echo "3. bag"
BAG_OK=1
if [ -d "$BAG" ]; then
    ctrl_c "$P_BAG" bag
    BAG_OK=0
    for ((i = 0; i < BAG_WAIT * 2; i++)); do
        if [ -f "$BAG/metadata.yaml" ] && idle "$P_BAG"; then BAG_OK=1; break; fi
        sleep 0.5
    done
    if [ $BAG_OK = 1 ]; then
        echo "  bag: closed after $((i / 2)) s ($(du -sh "$BAG" 2>/dev/null | cut -f1), metadata.yaml written)"
    else
        echo "  bag: NOT closed after $BAG_WAIT s (no metadata.yaml or the recorder still runs): session left open"
    fi
else
    echo "  no ~/tiles_$RUN: the bag was never started"
    ctrl_c "$P_BAG" "preflight pane" && wait_idle "$P_BAG" "preflight pane" 5
fi

echo "4. T1 launch"
ctrl_c "$P_T1" T1 && { wait_idle "$P_T1" T1 30 || { ctrl_c "$P_T1" T1; wait_idle "$P_T1" T1 15; }; }

echo "5. log tails"
ctrl_c "$P_KEYS" "key lines"
[ -n "$P_VWATCH" ] && ctrl_c "$P_VWATCH" "vision watch"

if [ $BAG_OK = 0 ]; then
    echo "stop_run: the bag is still being written: look at the 'preflight + bag' pane (tmux attach -t $SESSION),"
    echo "          then close the session with: tmux kill-session -t $SESSION"
    exit 1
fi

echo "6. STOP pane"
if [ $MANUAL = 1 ] && ctrl_c "$P_STOP" STOP; then      # Ctrl-C clears whatever is typed there
    sleep 0.3
    tm send-keys -t "$P_STOP" -l -- lite3_manual
    tm send-keys -t "$P_STOP" Enter
    echo "  STOP: lite3_manual sent"
    sleep 1
    wait_idle "$P_STOP" "lite3_manual" 10
fi
echo "closing tmux session '$SESSION'; logs: ~/t1_$RUN.log ~/bt_$RUN.log ~/vision_$RUN.log ~/cvf_$RUN.log ~/rep_$RUN.log ~/detector_$RUN.log"
echo "  vision files: ~/scene_log_$RUN/ ~/findings_$RUN.csv ~/task_reports_$RUN.jsonl"
echo "fetch on the laptop: bash laptop_tools/run/fetch.sh $RUN"
tm kill-session -t "=$SESSION"
