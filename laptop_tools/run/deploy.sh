#!/usr/bin/env bash
# Laptop: put one commit's tile packages on the robot and build them there.
#
#   bash laptop_tools/run/deploy.sh e42c3a2        # a commit, branch or tag of this repo
#
# 1. git archive <commit> of the six packages into ~/v1_code (emptied first), LF line endings
#    whatever this machine's core.autocrlf (21 Nov: from Windows, autocrlf=true put CRLF in the
#    archive and the robot's bash scripts failed with "$'\r': command not found")
# 2. scp -r them into robot:~/<RUN_WS>/src/ (merged over what is there, as before)
# 3. colcon build --symlink-install of the six packages on the robot; the summary is printed,
#    the whole build output is in ~/v1_code/build.log
# 4. the commit is written to robot:~/<RUN_WS>/DEPLOYED (start_run.sh prints it)
# Env: REPO (default this repo), ROBOT (default robot), RUN_WS (the robot's workspace, default
# ws_tiles; ws_bt, ~/ws_bt or /home/user/ws_bt; start_run.sh takes the same RUN_WS).
#   RUN_WS=ws_bt bash laptop_tools/run/deploy.sh HEAD

set -u
set -o pipefail
REPO=${REPO:-$HOME/Documents/30_119_Intelligent_Robotics/lite3_terrain_unified}
ROBOT=${ROBOT:-robot}
PKGS="lite3_tiles lite3_uneven_terrain lite3_interfaces lite3_climb lite3_bt lite3_course"
BUILD_ORDER="lite3_interfaces lite3_climb lite3_uneven_terrain lite3_tiles lite3_bt lite3_course"
# The robot's workspace: relative to its home (the ~ expands on the robot), or an absolute path.
RWS=${RUN_WS:-ws_tiles}
RWS=${RWS#\~/}
RWS=${RWS#"$HOME"/}          # RUN_WS=~/ws_bt unquoted: the laptop's shell made it the laptop's home
RWS=${RWS%/}
[[ $RWS =~ ^[A-Za-z0-9_./-]+$ ]] || { echo "deploy: RUN_WS '$RWS': letters, digits, _ . / - only"; exit 2; }
if [[ $RWS == /* ]]; then RW=$RWS; else RW="~/$RWS"; fi

[ $# -eq 1 ] || { echo "usage: $0 <commit>"; exit 2; }
SHA=$(git -C "$REPO" rev-parse --verify --quiet "$1^{commit}") \
    || { echo "deploy: '$1' is not a commit in $REPO: nothing done"; exit 1; }
INFO=$(git -C "$REPO" log -1 --format='%h %s (%cd)' --date=format:'%d %b %H:%M' "$SHA")
echo "deploying $INFO to $ROBOT:$RW"
git -C "$REPO" cat-file -e "$SHA:korea_gt/src/lite3_tiles/tools/run/start_run.sh" 2>/dev/null \
    || echo "note: this commit has no run scripts (korea_gt/src/lite3_tiles/tools/run/): start_run.sh will be missing on the robot"

paths=()
for p in $PKGS; do paths+=("korea_gt/src/$p"); done
rm -rf "${HOME:?}/v1_code" && mkdir -p "${HOME:?}/v1_code" \
    && git -C "$REPO" -c core.autocrlf=false -c core.eol=lf archive "$SHA" "${paths[@]}" \
        | tar -x -C "${HOME:?}/v1_code" \
    || { echo "deploy: export failed"; exit 1; }
echo "exported to ~/v1_code"

S="${HOME:?}/v1_code/korea_gt/src"
srcs=()
for p in $PKGS; do srcs+=("$S/$p"); done
ssh -o ConnectTimeout=5 "$ROBOT" "mkdir -p $RW/src" \
    && scp -o ConnectTimeout=5 -q -r "${srcs[@]}" "$ROBOT:$RW/src/" \
    || { echo "deploy: copy to $ROBOT failed (robot on? ssh $ROBOT)"; exit 1; }
echo "copied to $ROBOT:$RW/src/"

echo "building on $ROBOT (output in ~/v1_code/build.log) ..."
ssh -o ConnectTimeout=5 "$ROBOT" "source ~/ros2_ws/install/setup.bash && source ~/lite3_ws/install/setup.bash && source ~/korea_gt/install/setup.bash && cd $RW && colcon build --symlink-install --packages-select $BUILD_ORDER" \
    > "${HOME:?}/v1_code/build.log" 2>&1
rc=$?
grep -E "^(Summary|Finished|Failed|Aborted)|packages? (finished|failed|aborted|had stderr)|^--- stderr|^Traceback|Error" "${HOME:?}/v1_code/build.log" | tail -n 30
if [ $rc -ne 0 ]; then
    echo "deploy: BUILD FAILED on $ROBOT (exit $rc); last lines of ~/v1_code/build.log:"
    tail -n 25 "${HOME:?}/v1_code/build.log"
    exit 1
fi
ssh -o ConnectTimeout=5 "$ROBOT" "cat > $RW/DEPLOYED" <<< "$INFO  [$SHA, deployed $(date '+%d %b %H:%M')]" \
    || echo "note: could not write $RW/DEPLOYED"
echo "deploy: ok, $INFO is built on $ROBOT in $RW"
