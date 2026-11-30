#!/usr/bin/env bash
# Start (or resume) the approved speech_vast_v2 r4-amendment-1 research queue
# in a persistent tmux session. Refuses to start a second GPU worker.
# Usage: bash scripts/v2_queue.sh [plan.json] [--groups ...]
set -euo pipefail
cd "$(dirname "$0")/.."
REPO="$PWD"
SESSION="${CCSPEECH_TMUX:-ccspeech_v2_queue}"
RESEARCH="runs/vast_v2/research"
PLAN="${1:-$RESEARCH/plan_core.json}"
shift || true
if pgrep -f "ccspeech v2 run" >/dev/null || tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "A v2 queue (process or tmux session $SESSION) is already active; inspect it, do not start a second GPU worker." >&2
  exit 1
fi
for file in "$RESEARCH/protocol.json" "$PLAN" "$RESEARCH/operational.json" runs/vast_v2/session.json; do
  test -f "$file" || { echo "Missing $file" >&2; exit 1; }
done
LOG="$RESEARCH/queue_$(date -u +%Y%m%dT%H%M%SZ).log"
tmux new-session -d -s "$SESSION" "cd '$REPO' && source .venv/bin/activate && \
  export HF_HOME='$REPO/artifacts/huggingface' TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 && \
  python -m ccspeech v2 run --protocol $RESEARCH/protocol.json --plan $PLAN --root runs/vast_v2/campaign \
    --session runs/vast_v2/session.json --operational $RESEARCH/operational.json $* 2>&1 | tee -a '$LOG'; \
  echo \"queue exited: \$(date -u)\" | tee -a '$LOG'; exec bash"
echo "Started tmux session $SESSION; log $LOG"
