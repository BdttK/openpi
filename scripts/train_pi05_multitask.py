"""Train ``pi05_piper_multitask`` with a custom save schedule and live full-validation.

Standalone variant of the official ``scripts/train.py`` (left untouched), adapted
from ``scripts/train_pi05_eval.py`` for the merged multi-task dataset. Two
differences from the single-task version:

* ``VAL_REPO_ID`` points at the merged val set (``cobotmagic_Real_multitask_val``)
  and the validation frame count is taken from ``len(dataset)`` instead of a
  hard-coded constant (it changes with the number of selected tasks);
* validation runs at ``VAL_STEPS`` (no disk), full checkpoints are saved only at
  ``SAVE_STEPS`` (subset of ``VAL_STEPS``) to bound disk.

Per-episode prompts are recovered via ``prompt_from_task=True`` in the
``pi05_piper_multitask`` config (see ``patch_config.py``). Usage:

    python scripts/train_pi05_multitask.py pi05_piper_multitask \
        --exp-name cobotmagic-multitask-20000 \
        --checkpoint-base-dir /efs/shicheng/siyuan/robot-ws/checkpoints/openpi \
        --fsdp-devices 8 \
        --num-train-steps 20000
"""

import os
import tempfile

# Keep temporary files (torchvideo decoding, IPC) off the shared filesystem to
# avoid NFS ".nfs*" cleanup warnings. Override with OPENPI_TMPDIR if needed.
_OPENPI_TMPDIR = os.environ.get("OPENPI_TMPDIR", "/tmp/openpi-train")
os.makedirs(_OPENPI_TMPDIR, mode=0o700, exist_ok=True)
os.environ["TMPDIR"] = _OPENPI_TMPDIR
tempfile.tempdir = _OPENPI_TMPDIR

import dataclasses
import functools
import json
import logging
import math
import platform
from pathlib import Path
from typing import Any

import etils.epath as epath
import flax.nnx as nnx
from flax.training import common_utils
import flax.traverse_util as traverse_util
import jax
import jax.experimental
import jax.numpy as jnp
import numpy as np
import optax
import torch
import tqdm_loggable.auto as tqdm
import wandb

import openpi.models.model as _model
import openpi.shared.array_typing as at
import openpi.shared.nnx_utils as nnx_utils
import openpi.shared.normalize as _normalize
import openpi.training.checkpoints as _checkpoints
import openpi.training.config as _config
import openpi.training.data_loader as _data_loader
import openpi.training.optimizer as _optimizer
import openpi.training.sharding as sharding
import openpi.training.utils as training_utils
import openpi.training.weight_loaders as _weight_loaders


# --------------------------------------------------------------------------- #
# Experiment-specific settings. Adjust these, not the training loop.
# --------------------------------------------------------------------------- #

# Steps at which we run full validation (no disk; logs eval/val_loss + appends
# validation_history.jsonl).
VAL_STEPS: tuple[int, ...] = (500, 1000, 2000, 4000, 6000, 8000, 10000, 12000, 15000, 18000, 20000)

# Steps at which we save a full checkpoint (~25GB each, incl. optimizer state for
# resume). Subset of VAL_STEPS; all multiples of keep_period (gcd = 500).
SAVE_STEPS: tuple[int, ...] = (500, 5000, 10000, 15000, 20000)

# Held-out merged LeRobot dataset (materialized by merge_multitask.py).
VAL_REPO_ID: str = "RoboSynChallenge/cobotmagic_Real_multitask_val"

# Fixed validation noise seed, folded-in by batch index (reproducible).
VAL_SEED: int = 42


# --------------------------------------------------------------------------- #
# Copied verbatim from the official scripts/train.py (no changes).
# --------------------------------------------------------------------------- #


def init_logging():
    """Custom logging format for better readability."""
    level_mapping = {"DEBUG": "D", "INFO": "I", "WARNING": "W", "ERROR": "E", "CRITICAL": "C"}

    class CustomFormatter(logging.Formatter):
        def format(self, record):
            record.levelname = level_mapping.get(record.levelname, record.levelname)
            return super().format(record)

    formatter = CustomFormatter(
        fmt="%(asctime)s.%(msecs)03d [%(levelname)s] %(message)-80s (%(process)d:%(filename)s:%(lineno)s)",
        datefmt="%H:%M:%S",
    )

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    logger.handlers[0].setFormatter(formatter)


def init_wandb(config: _config.TrainConfig, *, resuming: bool, log_code: bool = False, enabled: bool = True):
    if not enabled:
        wandb.init(mode="disabled")
        return

    ckpt_dir = config.checkpoint_dir
    if not ckpt_dir.exists():
        raise FileNotFoundError(f"Checkpoint directory {ckpt_dir} does not exist.")
    if resuming:
        run_id = (ckpt_dir / "wandb_id.txt").read_text().strip()
        wandb.init(id=run_id, resume="must", project=config.project_name)
    else:
        wandb.init(
            name=config.exp_name,
            config=dataclasses.asdict(config),
            project=config.project_name,
        )
        (ckpt_dir / "wandb_id.txt").write_text(wandb.run.id)

    if log_code:
        wandb.run.log_code(epath.Path(__file__).parent.parent)


def _load_weights_and_validate(loader: _weight_loaders.WeightLoader, params_shape: at.Params) -> at.Params:
    """Loads and validates the weights. Returns a loaded subset of the weights."""
    loaded_params = loader.load(params_shape)
    at.check_pytree_equality(expected=params_shape, got=loaded_params, check_shapes=True, check_dtypes=True)

    return traverse_util.unflatten_dict(
        {k: v for k, v in traverse_util.flatten_dict(loaded_params).items() if not isinstance(v, jax.ShapeDtypeStruct)}
    )


@at.typecheck
def init_train_state(
    config: _config.TrainConfig, init_rng: at.KeyArrayLike, mesh: jax.sharding.Mesh, *, resume: bool
) -> tuple[training_utils.TrainState, Any]:
    tx = _optimizer.create_optimizer(config.optimizer, config.lr_schedule, weight_decay_mask=None)

    def init(rng: at.KeyArrayLike, partial_params: at.Params | None = None) -> training_utils.TrainState:
        rng, model_rng = jax.random.split(rng)
        model = config.model.create(model_rng)

        if partial_params is not None:
            graphdef, state = nnx.split(model)
            state.replace_by_pure_dict(partial_params)
            model = nnx.merge(graphdef, state)

        params = nnx.state(model)
        params = nnx_utils.state_map(params, config.freeze_filter, lambda p: p.replace(p.value.astype(jnp.bfloat16)))

        return training_utils.TrainState(
            step=0,
            params=params,
            model_def=nnx.graphdef(model),
            tx=tx,
            opt_state=tx.init(params.filter(config.trainable_filter)),
            ema_decay=config.ema_decay,
            ema_params=None if config.ema_decay is None else params,
        )

    train_state_shape = jax.eval_shape(init, init_rng)
    state_sharding = sharding.fsdp_sharding(train_state_shape, mesh, log=True)

    if resume:
        return train_state_shape, state_sharding

    partial_params = _load_weights_and_validate(config.weight_loader, train_state_shape.params.to_pure_dict())
    replicated_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    train_state = jax.jit(
        init,
        donate_argnums=(1,),
        in_shardings=replicated_sharding,
        out_shardings=state_sharding,
    )(init_rng, partial_params)

    return train_state, state_sharding


@at.typecheck
def train_step(
    config: _config.TrainConfig,
    rng: at.KeyArrayLike,
    state: training_utils.TrainState,
    batch: tuple[_model.Observation, _model.Actions],
) -> tuple[training_utils.TrainState, dict[str, at.Array]]:
    model = nnx.merge(state.model_def, state.params)
    model.train()

    @at.typecheck
    def loss_fn(
        model: _model.BaseModel, rng: at.KeyArrayLike, observation: _model.Observation, actions: _model.Actions
    ):
        chunked_loss = model.compute_loss(rng, observation, actions, train=True)
        return jnp.mean(chunked_loss)

    train_rng = jax.random.fold_in(rng, state.step)
    observation, actions = batch

    diff_state = nnx.DiffState(0, config.trainable_filter)
    loss, grads = nnx.value_and_grad(loss_fn, argnums=diff_state)(model, train_rng, observation, actions)

    params = state.params.filter(config.trainable_filter)
    updates, new_opt_state = state.tx.update(grads, state.opt_state, params)
    new_params = optax.apply_updates(params, updates)

    nnx.update(model, new_params)
    new_params = nnx.state(model)

    new_state = dataclasses.replace(state, step=state.step + 1, params=new_params, opt_state=new_opt_state)
    if state.ema_decay is not None:
        new_state = dataclasses.replace(
            new_state,
            ema_params=jax.tree.map(
                lambda old, new: state.ema_decay * old + (1 - state.ema_decay) * new, state.ema_params, new_params
            ),
        )

    kernel_params = nnx.state(
        model,
        nnx.All(
            nnx.Param,
            nnx.Not(nnx_utils.PathRegex(".*/(bias|scale|pos_embedding|input_embedding)")),
            lambda _, x: x.value.ndim > 1,
        ),
    )
    info = {
        "loss": loss,
        "grad_norm": optax.global_norm(grads),
        "param_norm": optax.global_norm(kernel_params),
    }
    return new_state, info


# --------------------------------------------------------------------------- #
# Full validation (adapted from the phase-5 validator / train_pi05_eval.py).
# The frame count is dynamic: it is the number of frames in the merged val set.
# --------------------------------------------------------------------------- #


class Validator:
    """Full-frame EMA validation with fixed noise and train-only normalization."""

    def __init__(
        self,
        config: _config.TrainConfig,
        data_sharding: jax.sharding.NamedSharding,
        checkpoint_dir: Path,
        val_repo_id: str = VAL_REPO_ID,
    ):
        self.config = config
        self.sharding = data_sharding
        self.checkpoint_dir = checkpoint_dir

        # Reuse the *train* data config (norm stats + asset_id) and only swap the
        # repo_id to the held-out split. This keeps train-only normalization.
        train = config.data.create(config.assets_dirs, config.model)
        val = dataclasses.replace(train, repo_id=val_repo_id)
        assert val.norm_stats is not None and val.asset_id == train.asset_id

        ds = _data_loader.create_torch_dataset(val, config.model.action_horizon, config.model)
        dataset = _data_loader.transform_dataset(ds, val)
        self.num_frames = len(dataset)  # dynamic: 110 episodes for all 11 tasks

        # Running-min val loss for the "improved" flag (survives resume).
        self.best_val = float("inf")
        hist = self.checkpoint_dir / "validation_history.jsonl"
        if hist.exists():
            for line in hist.read_text().splitlines():
                if line.strip():
                    self.best_val = min(self.best_val, json.loads(line)["validation_loss"])

        self.loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=_data_loader._collate_fn,
            drop_last=False,
        )
        self.compiled = None

    def evaluate(self, state: training_utils.TrainState, step: int) -> float:
        if self.compiled is None:
            graphdef = state.model_def

            def loss_fn(params, rng, observation, actions):
                model = nnx.merge(graphdef, params)
                model.eval()
                loss = model.compute_loss(rng, observation, actions, train=False)
                return jnp.mean(loss, axis=tuple(range(1, loss.ndim)))

            self.compiled = jax.jit(loss_fn)

        params = state.ema_params if state.ema_params is not None else state.params
        total, count = 0.0, 0
        for i, batch in enumerate(self.loader):
            n = len(batch["actions"])
            if n < self.config.batch_size:
                batch = jax.tree.map(
                    lambda x: np.concatenate([x, np.repeat(x[-1:], self.config.batch_size - n, axis=0)]), batch
                )
            batch = jax.tree.map(lambda x: jax.make_array_from_process_local_data(self.sharding, x), batch)
            actions = batch.pop("actions")
            obs = _model.Observation.from_dict(batch)
            loss = self.compiled(params, jax.random.fold_in(jax.random.key(VAL_SEED), i), obs, actions)
            values = np.asarray(jax.device_get(loss))[:n]
            assert np.isfinite(values).all()
            total += float(values.sum())
            count += n

        assert count == self.num_frames, f"validated {count} frames, expected {self.num_frames}"
        value = total / count

        improved = value < self.best_val
        self.best_val = min(self.best_val, value)

        history_file = self.checkpoint_dir / "validation_history.jsonl"
        record = {
            "step": step,
            "validation_loss": value,
            "frames": count,
            "improved": improved,
            "parameter_type": "ema" if state.ema_params is not None else "raw",
        }
        with history_file.open("a") as f:
            f.write(json.dumps(record) + "\n")

        # Only record a deployable best when the checkpoint actually exists at
        # this step (validation runs at more steps than we save).
        ckpt_path = self.checkpoint_dir / str(step)
        best_file = self.checkpoint_dir / "best_checkpoint.json"
        if ckpt_path.exists():
            best = (
                json.loads(best_file.read_text())
                if best_file.exists()
                else {"validation_loss": float("inf"), "step": 0}
            )
            if value < best["validation_loss"]:
                best_record = {
                    **record,
                    "checkpoint_path": str(ckpt_path),
                    "protocol": "all_val_frames_seed42_fold_in_batch_train_norm",
                }
                tmp = best_file.with_suffix(".tmp")
                tmp.write_text(json.dumps(best_record, indent=2))
                tmp.replace(best_file)

        return value


# --------------------------------------------------------------------------- #
# Main: official training loop + custom save schedule + live validation.
# --------------------------------------------------------------------------- #


def save_deployable(
    checkpoint_manager: _checkpoints.ocp.CheckpointManager,
    state: training_utils.TrainState,
    data_loader: _data_loader.DataLoader,
    step: int,
):
    """Save only deployable artifacts (EMA params + norm stats), no optimizer state.

    Mirrors ``_checkpoints.save_state`` but omits the ``train_state`` item (the
    Adam optimizer state + raw params used only to resume), so each checkpoint is
    ~7GB (EMA weights + assets) instead of ~25GB. No mid-run resume.
    """
    def save_assets(directory: epath.Path):
        data_config = data_loader.data_config()
        norm_stats = data_config.norm_stats
        if norm_stats is not None and data_config.asset_id is not None:
            _normalize.save(directory / data_config.asset_id, norm_stats)

    with at.disable_typechecking():
        _, params = _checkpoints._split_params(state)
    items = {
        "assets": save_assets,
        "params": {"params": params},
    }
    checkpoint_manager.save(step, items)


def main(config: _config.TrainConfig):
    init_logging()
    logging.info(f"Running on: {platform.node()}")

    if config.batch_size % jax.device_count() != 0:
        raise ValueError(
            f"Batch size {config.batch_size} must be divisible by the number of devices {jax.device_count()}."
        )

    jax.config.update(
        "jax_compilation_cache_dir",
        os.environ.get("JAX_COMPILATION_CACHE_DIR", str(epath.Path("~/.cache/jax").expanduser())),
    )

    keep_period = functools.reduce(math.gcd, [*SAVE_STEPS, config.num_train_steps])
    for s in SAVE_STEPS:
        assert s % keep_period == 0

    rng = jax.random.key(config.seed)
    train_rng, init_rng = jax.random.split(rng)

    mesh = sharding.make_mesh(config.fsdp_devices)
    data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    replicated_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    checkpoint_manager, resuming = _checkpoints.initialize_checkpoint_dir(
        config.checkpoint_dir,
        keep_period=keep_period,
        overwrite=config.overwrite,
        resume=config.resume,
    )
    init_wandb(config, resuming=resuming, enabled=config.wandb_enabled)

    data_loader = _data_loader.create_data_loader(
        config,
        sharding=data_sharding,
        shuffle=True,
    )
    data_iter = iter(data_loader)
    batch = next(data_iter)
    logging.info(f"Initialized data loader:\n{training_utils.array_tree_to_info(batch)}")

    images_to_log = [
        wandb.Image(np.concatenate([np.array(img[i]) for img in batch[0].images.values()], axis=1))
        for i in range(min(5, len(next(iter(batch[0].images.values())))))
    ]
    if not resuming:
        wandb.log({"camera_views": images_to_log}, step=0, commit=True)

    train_state, train_state_sharding = init_train_state(config, init_rng, mesh, resume=resuming)
    jax.block_until_ready(train_state)
    logging.info(f"Initialized train state:\n{training_utils.array_tree_to_info(train_state.params)}")

    if resuming:
        train_state = _checkpoints.restore_state(checkpoint_manager, train_state, data_loader)

    validator = Validator(config, data_sharding, config.checkpoint_dir)

    ptrain_step = jax.jit(
        functools.partial(train_step, config),
        in_shardings=(replicated_sharding, train_state_sharding, data_sharding),
        out_shardings=(train_state_sharding, replicated_sharding),
        donate_argnums=(1,),
    )

    start_step = int(train_state.step)
    pbar = tqdm.tqdm(
        range(start_step, config.num_train_steps),
        initial=start_step,
        total=config.num_train_steps,
        dynamic_ncols=True,
    )

    infos = []
    for step in pbar:
        with sharding.set_mesh(mesh):
            train_state, info = ptrain_step(train_rng, train_state, batch)
        completed_step = step + 1
        infos.append(info)

        if completed_step % config.log_interval == 0:
            stacked_infos = common_utils.stack_forest(infos)
            reduced_info = jax.device_get(jax.tree.map(jnp.mean, stacked_infos))
            info_str = ", ".join(f"{k}={v:.4f}" for k, v in reduced_info.items())
            pbar.write(f"Step {completed_step}: {info_str}")
            wandb.log(reduced_info, step=completed_step, commit=completed_step not in VAL_STEPS and completed_step != config.num_train_steps)
            infos = []

        batch = next(data_iter)

        if completed_step in SAVE_STEPS or completed_step == config.num_train_steps:
            save_deployable(checkpoint_manager, train_state, data_loader, completed_step)
            checkpoint_manager.wait_until_finished()
        if completed_step in VAL_STEPS or completed_step == config.num_train_steps:
            with sharding.set_mesh(mesh):
                val_loss = validator.evaluate(train_state, completed_step)
            wandb.log(
                {"eval/val_loss": val_loss, "eval/frames": validator.num_frames, "completed_step": completed_step},
                step=completed_step,
                commit=True,
            )
            pbar.write(f"Step {completed_step}: eval/val_loss={val_loss:.6f}")

    logging.info("Waiting for checkpoint manager to finish")
    checkpoint_manager.wait_until_finished()


if __name__ == "__main__":
    main(_config.cli())
