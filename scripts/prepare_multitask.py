"""Compute train-only normalization stats for the merged multi-task train set.

Same protocol as experiment 5's ``prepare_pi05.py``: pi0.5 uses quantile
normalization, 14 selected joint+gripper dims (``_SELECT_14``), delta joints +
absolute gripper (``use_delta_joint_actions=true``), 50-step action horizon.
Only difference: runs over the merged N-task train set via the new
``pi05_piper_multitask`` config.

Run AFTER ``merge_multitask.py`` and AFTER applying ``patch_config.py``, BEFORE
training.
"""

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from openpi.training import config as cfg
from openpi.shared import normalize, download
from openpi.policies.piper_policy import _SELECT_14
from openpi import transforms

W = Path("/efs/shicheng/siyuan/robot-ws")
R = W / "repos/openpi"
REPORT = W / "repos/FastWAM-RL/new-server-result/8"
MANIFEST = W / "data" / "RoboSynChallenge" / "cobotmagic_Real_multitask_split_manifest.json"

config = cfg.get_config("pi05_piper_multitask")
root = W / "data" / config.data.repo_id

stats = {k: normalize.RunningStats() for k in ["state", "actions"]}
mask = np.asarray(transforms.make_bool_mask(6, -1, 6, -1))

count = 0
for path in sorted((root / "data").glob("chunk-*/*.parquet")):
    table = pq.read_table(path)
    state = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)[:, _SELECT_14]
    actions = np.asarray(table["action"].to_pylist(), dtype=np.float32)[:, _SELECT_14]
    stats["state"].update(state)
    for start in range(0, len(state), 128):
        t = np.arange(start, min(start + 128, len(state)))
        chunk = actions[np.minimum(t[:, None] + np.arange(config.model.action_horizon), len(state) - 1)].copy()
        if config.data.use_delta_joint_actions:
            chunk -= np.where(mask, state[t], 0)[:, None, :]
        stats["actions"].update(chunk)
    count += len(state)

expected = None
if MANIFEST.exists():
    expected = json.loads(MANIFEST.read_text())["datasets"]["train"]["frames"]
    assert count == expected, f"expected {expected} frames from manifest, got {count}"

output = config.assets_dirs / config.data.repo_id
normalize.save(output, {k: v.get_statistics() for k, v in stats.items()})
print(f"TRAIN_ONLY_NORM_COMPLETE frames={count} path={output}", flush=True)

(REPORT / "multitask_normalization.json").write_text(
    json.dumps(
        dict(
            frames=count,
            path=str(output),
            action_horizon=config.model.action_horizon,
            selected_dimensions=_SELECT_14,
            delta_joints=config.data.use_delta_joint_actions,
        ),
        indent=2,
    )
)

# Warm the pi05_base download too (same as prepare_pi05.py).
print(download.maybe_download("gs://openpi-assets/checkpoints/pi05_base/params"), flush=True)
print("MULTITASK_PREPARATION_COMPLETE", flush=True)
