#!/usr/bin/env bash
# Start, resume, watch or stop the neural-network session (src/nn_agent.py) as a background user service, so that it
# keeps running when the terminal or Claude Code is closed. It stops if the user logs out or the laptop sleeps
# (closing the lid suspends the laptop; the session continues after wake-up).
#
#   src/nn_session.sh start     first start (refuses if a session record already exists)
#   src/nn_session.sh resume    continue a stopped session from its saved state
#   src/nn_session.sh status    is it running, and the last lines of the progress log
#   src/nn_session.sh stop      ask it to stop after the current step (jobs are stopped; state is kept)
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
OUT=data/derived/nn_session/run1
WORK=data/derived/nn_session/work
UNIT=fablenn-session
KEY="${NN_KEY_FILE:?set NN_KEY_FILE to the file that holds the Anthropic API key}"
LOG="$PWD/results/nn_session.log"
case "${1:-status}" in
  start|resume)
    if systemctl --user is-active --quiet "$UNIT"; then echo "the session is already running"; exit 1; fi
    EXTRA=(); [ "$1" = resume ] && EXTRA=(--resume)
    mkdir -p "$OUT" "$WORK"
    systemd-run --user --unit="$UNIT" --collect --quiet \
      -p WorkingDirectory="$PWD" -p StandardOutput=append:"$LOG" -p StandardError=append:"$LOG" \
      -p TimeoutStopSec=120 \
      systemd-inhibit --what=sleep:idle --who=fablenn --why="neural-network training session" \
      "$PWD/.venv/bin/python" -I src/nn_agent.py "$OUT" "$WORK" --key-file "$KEY" "${EXTRA[@]}" "${@:2}"
    echo "started as user service $UNIT; log: $LOG; progress: $OUT/progress.log"
    ;;
  status)
    systemctl --user is-active "$UNIT" || true
    tail -n "${2:-15}" "$OUT/progress.log" 2>/dev/null || echo "no progress log yet"
    ;;
  stop)
    systemctl --user stop "$UNIT" && echo "stopped"
    ;;
  *) echo "usage: $0 start|resume|status|stop"; exit 2 ;;
esac
