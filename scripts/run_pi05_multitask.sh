#!/usr/bin/env bash
# Launch pi0.5 multi-task fine-tuning (experiment 8).
#
# Usage:
#   bash scripts/run_pi05_multitask.sh "0,1,2,3,4,5,6,7,8,9,10" [extra train_pi05_multitask.py args...]
#
# The first argument is the comma-separated 0-indexed task list (see
# merge_multitask.py TASK_IDS). It is validated against the split manifest before
# training starts; run merge_multitask.py with the same --tasks first.
set -euo pipefail

TASKS="${1:?usage: run_pi05_multitask.sh <comma-separated task ids> [extra args...]}"
shift || true

W=/efs/shicheng/siyuan/robot-ws
MANIFEST="$W/data/RoboSynChallenge/cobotmagic_Real_multitask_split_manifest.json"
LOCK="$W/runtime/phase8/train_pi05.lock"

source "$W/runtime/phase5_env.sh"
export PYTHONPATH="$W/repos/openpi/src"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.9
export JAX_COMPILATION_CACHE_DIR="$W/cache/jax-phase8"
export OPENPI_TMPDIR=/tmp/siyuan-phase8-pi05
export TMPDIR="$OPENPI_TMPDIR"
export PYTHONUNBUFFERED=1
mkdir -p "$OPENPI_TMPDIR" "$JAX_COMPILATION_CACHE_DIR"
chmod 700 "$OPENPI_TMPDIR"

mkdir -p "$(dirname "$LOCK")"
exec 9>"$LOCK"
flock -n 9 || { echo "another training run holds the lock: $LOCK"; exit 75; }

# Validate --tasks against the manifest produced by merge_multitask.py.
python3 - "$TASKS" "$MANIFEST" <<'PY'
import json, sys
tasks = sorted(set(int(x) for x in sys.argv[1].split(",") if x.strip() != ""))
man = json.load(open(sys.argv[2]))
man_tasks = sorted(t["id"] for t in man["tasks"])
assert tasks == man_tasks, (
    f"--tasks {tasks} does not match manifest tasks {man_tasks}. "
    "Re-run merge_multitask.py with the same --tasks."
)
print(f"manifest OK: {len(tasks)} tasks, train={man['datasets']['train']['frames']} frames, val={man['datasets']['val']['frames']} frames")
PY

cd "$W/repos/openpi"
set +e
.venv/bin/python -u scripts/train_pi05_multitask.py pi05_piper_multitask \
  --exp-name cobotmagic-multitask-20000 \
  --checkpoint-base-dir "$W/checkpoints/openpi" \
  --fsdp-devices 8 --num-train-steps 20000 "$@"
code=$?
set -e

python3 - "$code" <<'PY'
from pathlib import Path
import datetime, json, sys
w = Path("/efs/shicheng/siyuan/robot-ws")
p = w / "checkpoints/openpi/pi05_piper_multitask/cobotmagic-multitask-20000"
r = w / "repos/FastWAM-RL/new-server-result/8"
code = int(sys.argv[1])
state = json.loads((r / "run_state.json").read_text()) if (r / "run_state.json").exists() else {}
state.update(exit_code=code, updated=datetime.datetime.now(datetime.timezone.utc).isoformat(),
             stage="awaiting_curve_review" if code == 0 else "training_failed")
if code == 0:
    h = [json.loads(x) for x in (p / "validation_history.jsonl").read_text().splitlines() if x]
    assert h[-1]["step"] == 20000
    (p / "TRAINING_COMPLETE").touch()
tmp = r / "run_state.tmp"; tmp.write_text(json.dumps(state, indent=2)); tmp.replace(r / "run_state.json")
PY
exit "$code"
