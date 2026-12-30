#!/usr/bin/env bash
# The TREE pane of start_run.sh --goal: send one command to the tile executor, only once it listens.
#
#   bash send_goal.sh 'goal 2 0'
#
# 22 Nov R6t: `ros2 topic pub -t 3` matched the bag recorder first ('Waiting for at least 1 matching
# subscription(s)'), sent its three messages within 1 s and quit before it had found the tile
# executor: the bag has the goal, the executor never got it, the robot stood. Now: wait (at most
# 30 s) until the executor's subscription shows on /tile_executor/command, then send three times
# once every subscriber seen then (the executor, the bag recorder) is matched (-w N).
# (The course tree, lite3_bt's TileAction, waits for the executor and checks it took the command.)
set -u
CMD=${1:?usage: send_goal.sh 'goal I J'}
TOPIC=/tile_executor/command
info=''
end=$((SECONDS + 30))
first=1
while :; do
    info=$(ros2 topic info -v "$TOPIC" 2>/dev/null)
    printf '%s\n' "$info" | grep -q 'Node name: tile_executor' && break
    [ "$SECONDS" -ge "$end" ] && break
    [ "$first" = 1 ] && echo "send_goal: waiting for the tile executor to listen on $TOPIC (at most 30 s)..."
    first=0
    sleep 0.5
done
if ! printf '%s\n' "$info" | grep -q 'Node name: tile_executor'; then
    echo "send_goal: the tile executor is not listening on $TOPIC after 30 s (T1 up?): NOT sent"
    exit 1
fi
n=$(printf '%s\n' "$info" | awk '/Subscription count/ {print $3; exit}')
[ -n "$n" ] && [ "$n" -ge 1 ] 2>/dev/null || n=1
echo "send_goal: $n subscriber(s) on $TOPIC, the tile executor among them: sending '$CMD'"
# (--max-wait-time-secs: a subscriber counted above may be gone, e.g. a closed echo; 22 Nov review)
ros2 topic pub -w "$n" --max-wait-time-secs 10 -t 3 -r 2 "$TOPIC" std_msgs/msg/String "{data: '$CMD'}"
echo "send_goal: sent. T1 shows 'GOAL' or 'goal held' now; if not, Up + Enter here (2 s or more later)"
# 22 Nov review: in --goal mode Ctrl-c here stopped nothing (this had exited), and the teleop
# resume's Up + Enter was taken as a redirect from the stopped mission's tile. Now this waits:
# Ctrl-c sends 'stop' (as the course tree's halt does); then teleop, lite3_auto, Up + Enter.
stop_robot() {
    trap - INT TERM
    echo
    echo "send_goal: Ctrl-c: sending 'stop' to the tile executor"
    ros2 topic pub -w 1 --max-wait-time-secs 5 -t 3 -r 5 "$TOPIC" std_msgs/msg/String "{data: 'stop'}" >/dev/null 2>&1
    echo "send_goal: stop sent. Teleop if needed, lite3_auto, then Up + Enter here resumes from where it stands"
    exit 0
}
trap stop_robot INT TERM
echo "send_goal: Ctrl-c here STOPS the robot (sends 'stop')"
while :; do sleep 1; done
