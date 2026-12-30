#!/usr/bin/env bash
# Laptop: copy a run's bag, logs and vision files off the robot, then delete there what was copied
# (only that). Then the robot's free disk.
#
#   bash laptop_tools/run/fetch.sh V3
#   bash laptop_tools/run/fetch.sh V4 --no-vision     # a start_run.sh --no-vision run: bag + t1/bt logs only
#
# To ~/bags/: tiles_<RUN>/ t1_ bt_ vision_ cvf_ rep_ detector_<RUN>.log, survivor_<RUN>/
# To ~/bags/vision_<RUN>/: scene_log/ (from ~/scene_log_<RUN>), task_reports.jsonl (from
#   ~/task_reports_<RUN>.jsonl), findings_<RUN>.csv (cv_findings) and the findings_<date>_<time>.csv
#   that bt_<RUN>.log says bt_runner wrote
# Env: ROBOT (default robot).
#
# 21 Nov V50: V50 started while `fetch.sh V49` was still copying, and its `rm -rf ~/scene_log ...`
# deleted V50's photo folder (every photo save failed). The vision nodes now write per-run files
# (lite3_course/run_files.py; start_run.sh passes -p run:=<RUN>) and this deletes only <RUN>'s.
# 21 Nov V50 too: V50 had no bag, the scp of ~/tiles_V50 failed and the && chain skipped everything
# else (nothing copied or deleted). Now each item is copied on its own: what is missing is said and
# skipped, and only what was copied is deleted.
# An old-style run (before per-run names: ~/scene_log, ~/task_reports.jsonl) still works: those are
# taken when the run has no per-run vision files, unless a run is open on the robot (they may be its).
# A run still open on the robot (tmux session `run` with RUN_NAME=<RUN>) is not fetched: stop_run.sh.

set -u
ROBOT=${ROBOT:-robot}
SSH_OPTS=(-o ConnectTimeout=5)
R=${1:-}
VISION=1
case "$#:${2:-}" in
    1:) ;;
    2:--no-vision) VISION=0 ;;
    *) echo "usage: $0 <RUN> [--no-vision]"; exit 2 ;;
esac
[[ $R =~ ^[A-Za-z0-9_]+$ ]] || { echo "usage: $0 <RUN> [--no-vision]   (RUN: letters, digits, _)"; exit 2; }

if [ $VISION = 1 ]; then
    NAMES="tiles_$R t1_$R.log bt_$R.log vision_$R.log cvf_$R.log rep_$R.log scene_log_$R findings_$R.csv task_reports_$R.jsonl vlm_queries_$R.jsonl mon_$R.jsonl scene_log task_reports.jsonl"
else
    NAMES="tiles_$R t1_$R.log bt_$R.log"
fi
NAMES="$NAMES detector_$R.log survivor_$R"     # the curtain detector (start_run.sh, 22 Nov)
# One ssh: the open run's name, which of NAMES exist, and the findings CSV(s) bt_<RUN>.log names
# (bt_runner's ReportFindings: "findings: written to /home/user/findings_<date>_<time>.csv").
REMOTE='cd ~ || exit 3
live=$(tmux show-environment -t =run RUN_NAME 2>/dev/null | sed -n "s/^RUN_NAME=//p")
echo "live ${live:-}"
for f in '"$NAMES"'; do [ -e "$f" ] && echo "have $f"; done
if [ '$VISION' = 1 ] && [ -f bt_'"$R"'.log ]; then
    grep -ao "findings: written to [A-Za-z0-9_/.-]*" bt_'"$R"'.log | sed "s/^findings: written to //" |
        while read -r p; do b=${p##*/}; [ "$p" = "$HOME/$b" ] && [ -f "$b" ] && echo "btcsv $b"; done
fi
true'
LIST=$(ssh "${SSH_OPTS[@]}" "$ROBOT" "$REMOTE") \
    || { echo "fetch: cannot reach $ROBOT: nothing copied or deleted"; exit 1; }

LIVE=$(printf '%s\n' "$LIST" | sed -n 's/^live //p' | head -n 1)
if [ -n "$LIVE" ] && [ "$LIVE" = "$R" ]; then
    echo "fetch: run $R is still open on $ROBOT (tmux session run): stop_run.sh first. Nothing copied or deleted"
    exit 1
fi
HAVE=" $(printf '%s\n' "$LIST" | sed -n 's/^have //p' | tr '\n' ' ')"
has() { [[ $HAVE == *" $1 "* ]]; }

# what to copy: "remote name|local path" (names checked again here: they go into an rm -rf)
ITEMS=()
add() { [[ $1 =~ ^[A-Za-z0-9_.-]+$ ]] && ITEMS+=("$1|$2"); }
mkdir -p ~/bags || exit 1
for f in "tiles_$R" "t1_$R.log" "bt_$R.log" "vision_$R.log" "cvf_$R.log" "rep_$R.log" \
         "detector_$R.log" "survivor_$R"; do
    has "$f" && add "$f" "$HOME/bags/$f"
done
if ! has "tiles_$R"; then
    echo "note: no bag ~/tiles_$R on $ROBOT (none recorded, or fetched already): the rest is copied"
fi
dirname_for() {    # the local folder for a scene_log: vision_<RUN>/scene_log, unless that is taken already
    local d="$HOME/bags/vision_$R/scene_log"
    [ -e "$d" ] && d="$HOME/bags/vision_$R/$1"
    printf '%s' "$d"
}
if [ $VISION = 1 ]; then
    V="$HOME/bags/vision_$R"
    mkdir -p "$V" || exit 1
    has "scene_log_$R" && add "scene_log_$R" "$(dirname_for "scene_log_$R")"
    has "task_reports_$R.jsonl" && add "task_reports_$R.jsonl" "$V/task_reports.jsonl"
    has "findings_$R.csv" && add "findings_$R.csv" "$V/findings_$R.csv"
    # (23 Nov: scene_node's query log and mission_monitor's event log; run_log reads the folder)
    has "vlm_queries_$R.jsonl" && add "vlm_queries_$R.jsonl" "$V/vlm_queries.jsonl"
    has "mon_$R.jsonl" && add "mon_$R.jsonl" "$V/mon.jsonl"
    for b in $(printf '%s\n' "$LIST" | sed -n 's/^btcsv //p'); do
        [[ $b =~ ^findings_[0-9]{8}_[0-9]{6}\.csv$ ]] && add "$b" "$V/$b"
    done
    if ! has "scene_log_$R" && ! has "task_reports_$R.jsonl" && ! has "findings_$R.csv"; then
        if has scene_log || has task_reports.jsonl; then
            if [ -n "$LIVE" ]; then
                echo "note: no per-run vision files for $R; the shared ~/scene_log / ~/task_reports.jsonl are"
                echo "      left alone: run $LIVE is open on $ROBOT and they may be its. Fetch $R again after it"
            else
                echo "note: no per-run vision files for $R: taking the shared ~/scene_log, ~/task_reports.jsonl (an old-style run)"
                has scene_log && add scene_log "$(dirname_for scene_log)"
                has task_reports.jsonl && add task_reports.jsonl "$V/task_reports.jsonl"
            fi
        else
            echo "note: no vision files for $R on $ROBOT (a run stopped before any room, or --no-vision?)"
        fi
    fi
fi
[ ${#ITEMS[@]} -gt 0 ] || { echo "fetch: nothing for $R on $ROBOT: nothing copied or deleted"; exit 1; }

DONE=() FAILED=()
for it in "${ITEMS[@]}"; do
    f=${it%%|*} dst=${it#*|}
    if scp "${SSH_OPTS[@]}" -r "$ROBOT:~/$f" "$dst"; then
        DONE+=("$f"); echo "  copied  ~/$f -> ${dst/#$HOME/\~}"
    else
        FAILED+=("$f"); echo "  FAILED  ~/$f (kept on $ROBOT)"
    fi
done
if [ ${#DONE[@]} -gt 0 ]; then
    if ssh "${SSH_OPTS[@]}" "$ROBOT" "cd ~ && rm -rf -- ${DONE[*]}"; then
        echo "deleted on $ROBOT: ${DONE[*]}"
    else
        echo "fetch: the delete on $ROBOT failed: the copies are on the laptop, the robot still has them"
        FAILED+=(delete)
    fi
fi
ssh "${SSH_OPTS[@]}" "$ROBOT" 'df -h ~ | tail -1'
if [ ${#FAILED[@]} -gt 0 ]; then
    echo "fetch: ${#FAILED[@]} step(s) failed (${FAILED[*]}): run fetch.sh $R again for what is left"
    exit 1
fi
exit 0
