"""Merge N single-task CobotMagic LeRobot v2.1 datasets into one multi-task
train/val pair, with per-episode ``task_index`` so ``prompt_from_task=True`` can
recover the right prompt at train time.

Task selection is controlled by ``--tasks`` (0-indexed, see ``TASK_IDS``):

    0 water_pouring      4 handle_basket       8 drawer_open_place
    1 open_pan           5 items_handover      9 click_bell
    2 item_assembly      6 table_rearrangement 10 sample_loading
    3 manipulate_pipette 7 mixer_operating

Split per task: 60 episodes -> 50 train + 10 val (``np.random.default_rng(42)``),
identical to experiment 5's rule but applied per task. Merge across the selected
tasks (order = ``TASK_IDS``):

  train: N x 50 episodes  (global task_index 0..N-1)
  val:   N x 10 episodes

Videos are symlinked (no copy). Each merged parquet rewrites ``episode_index``
(local 0..N-1), ``index`` (global frame offset) and ``task_index`` (global task
id); ``frame_index`` is left untouched. The merged ``meta/tasks.jsonl`` gets N
entries; prompts are read verbatim from each source ``meta/tasks.jsonl``.

Outputs (under ``WS/data/RoboSynChallenge``):
  cobotmagic_Real_multitask_train / cobotmagic_Real_multitask_val
and ``cobotmagic_Real_multitask_split_manifest.json`` (canonical manifest; a
copy is also written to the experiment-8 dir for the record).

Run BEFORE prepare_multitask.py / training. Re-running is idempotent.
"""

import argparse
import copy
import json
from pathlib import Path

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

WS = Path("/efs/shicheng/siyuan/robot-ws")
SRC_ROOT = WS / "data" / "RoboSynChallenge"
REPORT = WS / "repos/FastWAM-RL/new-server-result/8"
MANIFEST = SRC_ROOT / "cobotmagic_Real_multitask_split_manifest.json"
SEED = 42
N_VAL_PER_TASK = 10

# All 11 datasets in the RoboSynChallenge/real-data collection. Prompts are read
# from each dataset's meta/tasks.jsonl, NOT hard-coded here.
TASK_IDS = [
    "cobotmagic_Real_water_pouring",
    "cobotmagic_Real_open_pan",
    "cobotmagic_Real_item_assembly",
    "cobotmagic_Real_manipulate_pipette",
    "cobotmagic_Real_handle_basket",
    "cobotmagic_Real_items_handover",
    "cobotmagic_Real_table_rearrangement",
    "cobotmagic_Real_mixer_operating",
    "cobotmagic_Real_drawer_open_place",
    "cobotmagic_Real_click_bell",
    "cobotmagic_Real_sample_loading",
]


def rows(path: Path):
    return [json.loads(x) for x in path.read_text().splitlines() if x]


def dump(path: Path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n")


def aggregate(items):
    """Combine per-episode stats into dataset-level stats (copied from exp 5)."""
    out = {}
    for key in items[0]:
        vals = [x[key] for x in items]
        counts = np.array([v["count"] for v in vals], dtype=float)
        means = np.array([v["mean"] for v in vals])
        shape = (len(vals),) + (1,) * (means.ndim - 1)
        weights = counts.reshape(len(vals), -1)[:, 0].reshape(shape)
        mean = (means * weights).sum(axis=0) / weights.sum(axis=0)
        variance = ((np.array([v["std"] for v in vals]) ** 2 + (means - mean) ** 2) * weights).sum(axis=0) / weights.sum(axis=0)
        out[key] = dict(
            mean=mean.tolist(),
            std=np.sqrt(variance).tolist(),
            min=np.min([v["min"] for v in vals], axis=0).tolist(),
            max=np.max([v["max"] for v in vals], axis=0).tolist(),
            count=counts.sum(axis=0).astype(int).tolist(),
        )
    return out


def read_task(src: Path) -> str:
    tasks = rows(src / "meta" / "tasks.jsonl")
    assert len(tasks) == 1, f"{src}: expected exactly 1 task, got {len(tasks)}"
    assert tasks[0]["task_index"] == 0
    return tasks[0]["task"]


def build_merged(name: str, assignments: list[tuple[Path, list[int], int]]):
    """Materialize one merged dataset.

    assignments: list of (source_dir, sorted_original_episode_ids, global_task_index).
    """
    dst = SRC_ROOT / name
    dst.mkdir(parents=True, exist_ok=True)

    template_src = assignments[0][0]
    info = json.loads((template_src / "meta" / "info.json").read_text())
    assert info["codebase_version"] == "v2.1"

    cameras = [k for k, v in info["features"].items() if v["dtype"] == "video"]
    total_episodes = sum(len(ids) for _, ids, _ in assignments)

    expected_key = [{"task": a[0].name, "ids": a[1], "task_index": a[2]} for a in assignments]
    if (dst / "SPLIT_COMPLETE.json").exists():
        saved = json.loads((dst / "SPLIT_COMPLETE.json").read_text())
        if saved.get("assignment_key") == expected_key:
            print(f"{name}: already complete, skipping", flush=True)
            return saved

    (dst / "meta").mkdir(parents=True, exist_ok=True)

    all_tasks = []
    task_index_by_src = {}
    for src_dir, _, task_idx in assignments:
        if src_dir not in task_index_by_src:
            task_index_by_src[src_dir] = task_idx
            all_tasks.append({"task_index": task_idx, "task": read_task(src_dir)})
    all_tasks.sort(key=lambda t: t["task_index"])
    (dst / "meta" / "tasks.jsonl").write_text("".join(json.dumps(t) + "\n" for t in all_tasks))

    new_eps, new_stats = [], []
    offset = 0
    for src_dir, original_ids, task_idx in assignments:
        episodes = {e["episode_index"]: e for e in rows(src_dir / "meta" / "episodes.jsonl")}
        stats = {e["episode_index"]: e for e in rows(src_dir / "meta" / "episodes_stats.jsonl")}

        for local, original in enumerate(original_ids):
            merged_local = len(new_eps)

            source_file = src_dir / info["data_path"].format(episode_chunk=original // 1000, episode_index=original)
            target_file = dst / info["data_path"].format(episode_chunk=merged_local // 1000, episode_index=merged_local)
            target_file.parent.mkdir(parents=True, exist_ok=True)

            table = pq.read_table(source_file)
            n = len(table)
            assert n == episodes[original]["length"]

            for col, values in [
                ("episode_index", np.full(n, merged_local)),
                ("index", np.arange(offset, offset + n)),
                ("task_index", np.full(n, task_idx)),
            ]:
                idx = table.schema.get_field_index(col)
                table = table.set_column(
                    idx,
                    table.schema.field(idx),
                    pa.array(values, type=table.schema.field(idx).type),
                )
            pq.write_table(table, target_file)

            assert len(table["action"][0].as_py()) == 32
            assert len(table["observation.state"][0].as_py()) == 32

            for camera in cameras:
                source_video = src_dir / info["video_path"].format(
                    episode_chunk=original // 1000, episode_index=original, video_key=camera
                )
                target_video = dst / info["video_path"].format(
                    episode_chunk=merged_local // 1000, episode_index=merged_local, video_key=camera
                )
                assert source_video.is_file(), f"missing source video: {source_video}"
                target_video.parent.mkdir(parents=True, exist_ok=True)
                if not target_video.exists():
                    target_video.symlink_to(source_video)
                if merged_local == 0:
                    with av.open(str(target_video)) as container:
                        frame = next(container.decode(video=0))
                        assert (frame.height, frame.width) == (480, 640)

            e = copy.deepcopy(episodes[original])
            e["episode_index"] = merged_local
            new_eps.append(e)

            s = copy.deepcopy(stats[original])
            s["episode_index"] = merged_local
            for col, values in [
                ("episode_index", np.full(n, merged_local)),
                ("index", np.arange(offset, offset + n)),
                ("task_index", np.full(n, task_idx)),
            ]:
                a = np.asarray(values, dtype=float)
                s["stats"][col] = dict(min=[a.min()], max=[a.max()], mean=[a.mean()], std=[a.std()], count=[n])
            new_stats.append(s)
            offset += n

    updated = copy.deepcopy(info)
    updated.update(
        total_episodes=total_episodes,
        total_frames=offset,
        total_tasks=len(all_tasks),
        total_videos=total_episodes * len(cameras),
        total_chunks=1,
        splits={"train": f"0:{total_episodes}"},
    )
    dump(dst / "meta" / "info.json", updated)
    dump(dst / "meta" / "episodes.jsonl", new_eps)
    dump(dst / "meta" / "episodes_stats.jsonl", new_stats)
    dump(dst / "meta" / "stats.json", aggregate([x["stats"] for x in new_stats]))

    saved = dict(
        path=str(dst),
        episodes=total_episodes,
        frames=offset,
        tasks=len(all_tasks),
        video_mode="symlink_to_original",
        assignment_key=expected_key,
    )
    dump(dst / "SPLIT_COMPLETE.json", saved)
    return saved


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", required=True, help="comma-separated 0-indexed task ids, e.g. 0,1,2,3,4,5,6,7,8,9,10")
    args = parser.parse_args()
    task_ids = [int(x) for x in args.tasks.split(",") if x.strip() != ""]
    assert 0 < len(task_ids) <= len(TASK_IDS) and all(0 <= i < len(TASK_IDS) for i in task_ids)
    assert len(set(task_ids)) == len(task_ids), "duplicate task ids"

    per_task = {}
    for task_id in task_ids:
        src = SRC_ROOT / TASK_IDS[task_id]
        assert src.is_dir(), f"source dataset not found (download it first): {src}"
        info = json.loads((src / "meta" / "info.json").read_text())
        episodes = {e["episode_index"]: e for e in rows(src / "meta" / "episodes.jsonl")}
        assert info["codebase_version"] == "v2.1"
        assert len(episodes) == 60, f"{TASK_IDS[task_id]}: expected 60 episodes, got {len(episodes)}"
        prompt = read_task(src)

        order = np.random.default_rng(SEED).permutation(60)
        train = sorted(map(int, order[N_VAL_PER_TASK:]))
        val = sorted(map(int, order[:N_VAL_PER_TASK]))
        assert len(train) == 50 and len(val) == 10
        assert set(train).isdisjoint(val)
        per_task[task_id] = {"prompt": prompt, "train": train, "val": val}

    train_assignments = [(SRC_ROOT / TASK_IDS[i], per_task[i]["train"], j) for j, i in enumerate(task_ids)]
    val_assignments = [(SRC_ROOT / TASK_IDS[i], per_task[i]["val"], j) for j, i in enumerate(task_ids)]

    train_saved = build_merged("cobotmagic_Real_multitask_train", train_assignments)
    val_saved = build_merged("cobotmagic_Real_multitask_val", val_assignments)

    manifest = dict(
        seed=SEED,
        val_per_task=N_VAL_PER_TASK,
        tasks=[{"id": i, "dataset": TASK_IDS[i], "prompt": per_task[i]["prompt"]} for i in task_ids],
        datasets={"train": train_saved, "val": val_saved},
    )
    dump(MANIFEST, manifest)
    dump(REPORT / "split_manifest.json", manifest)  # record copy
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
