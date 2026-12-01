#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
RUN="runs/paper_lora_20261201"
PY=".venv/bin/python"
COMMON=(--protocol "$RUN/protocol.json" --root "$RUN/campaign"
        --session runs/vast_v2/session.json --operational runs/vast_v2/research/operational.json)
if ! "$PY" -c 'import json,pathlib,sys; p=pathlib.Path("runs/paper_lora_20261201/campaign/ledger/ledger.json"); sys.exit(0 if p.exists() and json.load(p.open())["final_test_opened"] else 1)'; then
  "$PY" -m ccspeech.training.paper_baselines run "${COMMON[@]}" --plan "$RUN/plan.json"
fi
if [ ! -f "$RUN/campaign/reports/reporting_manifest.json" ]; then
  "$PY" -m ccspeech.training.paper_baselines freeze-report "${COMMON[@]}"
fi
"$PY" - <<'PY' > "$RUN/test_job_order.txt"
import json
from pathlib import Path
root = Path('runs/paper_lora_20261201')
plan = json.load((root/'plan.json').open())
ledger = json.load((root/'campaign/ledger/ledger.json').open())
frozen = json.load((root/'campaign/reports/reporting_manifest.json').open())['content_hash']
done = {s['manifest']['job_key'] for s in ledger['snapshots'].values()
        if s['state'] == 'verified' and s['manifest']['kind'] == 'final_test'
        and s['manifest']['metadata'].get('reporting_manifest_hash') == frozen}
for job in plan['jobs']:
    if job['key'] not in done:
        print(job['key'])
PY
while IFS= read -r job; do
  "$PY" -m ccspeech.training.paper_baselines final-test "${COMMON[@]}" --plan "$RUN/plan.json" --job "$job"
done < "$RUN/test_job_order.txt"
"$PY" -m ccspeech.training.paper_baselines report "${COMMON[@]}" --split test --output "$RUN/campaign/reports/test_class_f1.json"
date -u '+PAPER_LORA_CAMPAIGN_COMPLETE %Y-%m-%dT%H:%M:%SZ'
