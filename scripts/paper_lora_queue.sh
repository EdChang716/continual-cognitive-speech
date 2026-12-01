#!/usr/bin/env bash
# Run the explicitly requested S6/J3 recipe comparison, then fixed-checkpoint tests.
set -euo pipefail
cd "$(dirname "$0")/.."
REPO="$PWD"
RUN="runs/paper_lora_20261201"
SESSION="${CCSPEECH_TMUX:-ccspeech_paper_lora_20261201}"
if [ -f "$RUN/AUDIT_HOLD.json" ]; then
  echo "Campaign held for input/model audit; see $RUN/AUDIT_HOLD.json" >&2
  exit 1
fi
if [ -f "$RUN/SOURCE_ONLY.json" ]; then
  echo "Only the source group is authorized; the nine-job queue includes deferred Joint fits." >&2
  exit 1
fi
if tmux has-session -t "$SESSION" 2>/dev/null || pgrep -f '[c]cspeech( v2 run|\.training\.paper_baselines run)' >/dev/null; then
  echo "An experiment worker/session is already active; inspect before launching." >&2
  exit 1
fi
for path in "$RUN/protocol.json" "$RUN/plan.json" runs/vast_v2/session.json runs/vast_v2/research/operational.json; do
  test -f "$path" || { echo "Missing $path" >&2; exit 1; }
done
LOG="$RUN/queue_$(date -u +%Y%m%dT%H%M%SZ).log"
tmux new-session -d -s "$SESSION" "cd '$REPO' && export HF_HOME='$REPO/artifacts/huggingface' HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false CUBLAS_WORKSPACE_CONFIG=:4096:8 && bash scripts/paper_lora_execute.sh > '$LOG' 2>&1"
echo "Started $SESSION; log $LOG"
