"""Train ``pi05_piper`` with a custom save schedule and live full-validation.

This is a standalone variant of the official ``scripts/train.py`` (which is left
untouched). It copies the official training loop and adds two things:

* saves at an explicit list of steps instead of a fixed ``save_interval``;
* at every saved step, runs the full 4454-frame EMA validation and logs
  ``eval/val_loss`` to wandb, so validation is visible *during* training.

It also overrides orbax's ``keep_period`` so that every saved checkpoint is
retained (the official loop hardcodes ``max_to_keep=1``, which would otherwise
prune the earlier checkpoints).

Usage (identical CLI to scripts/train.py):

    python scripts/train_pi05_eval.py pi05_piper \
        --exp-name cobotmagic-22000 \
        --checkpoint-base-dir /efs/shicheng/siyuan/robot-ws/checkpoints/openpi \
        --fsdp-devices 8 \
        --num-train-steps 22000

The save/eval step list is ``SAVE_STEPS`` below.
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

# Steps at which we save a checkpoint AND run full validation.
# All values must be multiples of the computed keep_period (their gcd), so that
# orbax retains every one of them. 22000 is the final step for a 22k run.
SAVE_STEPS: tuple[int, ...] = (500, 1000, 3000, 6000, 9000, 12000, 15000, 18000, 20000, 22000)

# Held-out LeRobot dataset (materialized by split_cobotmagic_50_10.py).
VAL_REPO_ID: str = "RoboSynChallenge/cobotmagic_Real_items_handover_val"

# Full validation set: 10 episodes, 4454 frames. Must match the split manifest.
VAL_FRAMES: int = 4454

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

    # Remove jax.ShapeDtypeStruct from the loaded params. This makes sure that only the loaded params are returned.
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
        # initialize the model (and its parameters).
        model = config.model.create(model_rng)

        # Merge the partial params into the model.
        if partial_params is not None:
            graphdef, state = nnx.split(model)
            # This will produce an error if the partial params are not a subset of the state.
            state.replace_by_pure_dict(partial_params)
            model = nnx.merge(graphdef, state)

        params = nnx.state(model)
        # Convert frozen params to bfloat16.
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

    # Initialize the train state and mix in the partial params.
    train_state = jax.jit(
        init,
        donate_argnums=(1,),  # donate the partial params buffer.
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

    # Filter out frozen params.
    diff_state = nnx.DiffState(0, config.trainable_filter)
    loss, grads = nnx.value_and_grad(loss_fn, argnums=diff_state)(model, train_rng, observation, actions)

    params = state.params.filter(config.trainable_filter)
    updates, new_opt_state = state.tx.update(grads, state.opt_state, params)
    new_params = optax.apply_updates(params, updates)

    # Update the model in place and return the new full state.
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

    # Filter out params that aren't kernels.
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
# Full validation (adapted from the phase-5 validator in new-server-result/5).
# --------------------------------------------------------------------------- #


class Validator:
    """Full 4454-frame EMA validation with fixed noise and train-only normalization."""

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
        assert len(dataset) == VAL_FRAMES, f"expected {VAL_FRAMES} val frames, got {len(dataset)}"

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

        assert count == VAL_FRAMES, f"validated {count} frames, expected {VAL_FRAMES}"
        value = total / count

        # Persist validation history + best, mirroring the phase-5 artifacts.
        history_file = self.checkpoint_dir / "validation_history.jsonl"
        best_file = self.checkpoint_dir / "best_checkpoint.json"
        best = (
            json.loads(best_file.read_text())
            if best_file.exists()
            else {"validation_loss": float("inf"), "step": 0}
        )
        improved = value < best["validation_loss"]
        record = {
            "step": step,
            "validation_loss": value,
            "frames": count,
            "improved": improved,
            "parameter_type": "ema" if state.ema_params is not None else "raw",
        }
        with history_file.open("a") as f:
            f.write(json.dumps(record) + "\n")
        if improved:
            record["checkpoint_path"] = str(self.checkpoint_dir / str(step))
            record["protocol"] = "all_4454_frames_seed42_fold_in_batch_train_norm"
            tmp = best_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(record, indent=2))
            tmp.replace(best_file)

        return value


# --------------------------------------------------------------------------- #
# Main: official training loop + custom save schedule + live validation.
# --------------------------------------------------------------------------- #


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

    # keep_period = gcd of every step we will save, so orbax's max_to_keep=1 does
    # not prune any of them (all saved steps are multiples of keep_period).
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

    # Log images from first batch to sanity check.
    images_to_log = [
        wandb.Image(np.concatenate([np.array(img[i]) for img in batch[0].images.values()], axis=1))
        for i in range(min(5, len(next(iter(batch[0].images.values())))))
    ]
    wandb.log({"camera_views": images_to_log}, step=0)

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
        completed_step = step + 1  # actual number of completed updates (matches checkpoint labels)
        infos.append(info)

        if completed_step % config.log_interval == 0:
            stacked_infos = common_utils.stack_forest(infos)
            reduced_info = jax.device_get(jax.tree.map(jnp.mean, stacked_infos))
            info_str = ", ".join(f"{k}={v:.4f}" for k, v in reduced_info.items())
            pbar.write(f"Step {completed_step}: {info_str}")
            wandb.log(reduced_info, step=completed_step)
            infos = []

        batch = next(data_iter)

        if completed_step in SAVE_STEPS or completed_step == config.num_train_steps:
            _checkpoints.save_state(checkpoint_manager, train_state, data_loader, completed_step)
            checkpoint_manager.wait_until_finished()
            with sharding.set_mesh(mesh):
                val_loss = validator.evaluate(train_state, completed_step)
            wandb.log(
                {"eval/val_loss": val_loss, "eval/frames": VAL_FRAMES, "completed_step": completed_step},
                step=completed_step,
            )
            pbar.write(f"Step {completed_step}: eval/val_loss={val_loss:.6f}")

    logging.info("Waiting for checkpoint manager to finish")
    checkpoint_manager.wait_until_finished()


if __name__ == "__main__":
    main(_config.cli())
