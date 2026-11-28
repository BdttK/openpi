"""Patch ``src/openpi/training/config.py`` for experiment 8 (multi-task pi0.5).

Adds:
  1. a ``prompt_from_task`` field to ``LeRobotPiperDataConfig`` (and passes it
     through in ``create()`` so ``DataConfig.prompt_from_task`` is set);
  2. a new ``pi05_piper_multitask`` config that points at the merged multi-task
     train set and enables per-episode prompts via ``prompt_from_task=True``.

Hyperparameters for the new config (confirmed 2026-11-28):
  lr peak 2e-5, warmup 200, cosine -> 1e-6; num_train_steps 20000; batch 128.

Idempotent: each edit is guarded by a substring check. Run once inside the openpi
checkout, then re-run ``prepare_multitask.py`` and ``train_pi05_multitask.py``.
A unified diff is written to ``openpi.patch`` for the record.
"""

from pathlib import Path
import subprocess

W = Path("/efs/shicheng/siyuan/robot-ws")
R = W / "repos/openpi"
p = R / "src/openpi/training/config.py"
s = p.read_text()

# ---- 1. Add prompt_from_task field to LeRobotPiperDataConfig -----------------
old_field = '''    joint-flip / gripper-angular transform is applied (`adapt_to_pi` is ignored).
    """

    @override'''
new_field = '''    joint-flip / gripper-angular transform is applied (`adapt_to_pi` is ignored).
    """

    # If true, use the LeRobot dataset's per-episode ``task_index`` (from
    # ``meta/tasks.jsonl``) as the prompt instead of ``default_prompt``. Requires
    # the repack structure to include ``"prompt": "prompt"`` so the injected
    # prompt survives repacking (see the ``pi05_piper_multitask`` config).
    prompt_from_task: bool = False

    @override'''
assert s.count(old_field) == 1, "LeRobotPiperDataConfig docstring anchor not unique/found"
s = s.replace(old_field, new_field)

# ---- 2. Pass prompt_from_task through in LeRobotPiperDataConfig.create() -----
old_create = '''    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        data_transforms = _transforms.Group(
            inputs=[piper_policy.PiperInputs()],
            outputs=[piper_policy.PiperOutputs()],
        )
        if self.use_delta_joint_actions:
            delta_action_mask = _transforms.make_bool_mask(6, -1, 6, -1)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions(delta_action_mask)],
            )

        model_transforms = ModelTransformFactory(default_prompt=self.default_prompt)(model_config)

        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=self.repack_transforms,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            action_sequence_keys=self.action_sequence_keys,
        )'''
new_create = '''    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        data_transforms = _transforms.Group(
            inputs=[piper_policy.PiperInputs()],
            outputs=[piper_policy.PiperOutputs()],
        )
        if self.use_delta_joint_actions:
            delta_action_mask = _transforms.make_bool_mask(6, -1, 6, -1)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions(delta_action_mask)],
            )

        model_transforms = ModelTransformFactory(default_prompt=self.default_prompt)(model_config)

        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=self.repack_transforms,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            action_sequence_keys=self.action_sequence_keys,
            prompt_from_task=self.prompt_from_task,
        )'''
assert s.count(old_create) == 1, "LeRobotPiperDataConfig.create anchor not unique/found"
s = s.replace(old_create, new_create)

# ---- 3. Add the pi05_piper_multitask config after pi05_piper -----------------
old_cfg_tail = '''        num_train_steps=1000,  # 50 train episodes; watch loss, adjust / early-stop
        batch_size=32,
        save_interval=200,  # ~5 checkpoints over 1000 steps (~25GB each incl. optimizer)
        keep_period=200,  # keep every saved step (200,400,...) so val loss can pick the best
    ),'''
new_cfg_tail = '''        num_train_steps=1000,  # 50 train episodes; watch loss, adjust / early-stop
        batch_size=32,
        save_interval=200,  # ~5 checkpoints over 1000 steps (~25GB each incl. optimizer)
        keep_period=200,  # keep every saved step (200,400,...) so val loss can pick the best
    ),
    TrainConfig(
        # Multi-task fine-tune pi0.5 on the merged CobotMagic Piper real-task set
        # (N x 50 = up to 550 train episodes, selected via merge_multitask.py
        # --tasks). Per-episode prompt comes from the dataset's task_index via
        # prompt_from_task=True.
        name="pi05_piper_multitask",
        model=pi0_config.Pi0Config(pi05=True),
        data=LeRobotPiperDataConfig(
            repo_id="RoboSynChallenge/cobotmagic_Real_multitask_train",
            prompt_from_task=True,
            default_prompt=None,
            repack_transforms=_transforms.Group(
                inputs=[
                    _transforms.RepackTransform(
                        {
                            "images": {
                                "cam_high": "observation.images.cam_high",
                                "cam_left_wrist": "observation.images.cam_left_wrist",
                                "cam_right_wrist": "observation.images.cam_right_wrist",
                            },
                            "state": "observation.state",
                            "actions": "action",
                            "prompt": "prompt",
                        }
                    )
                ]
            ),
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("gs://openpi-assets/checkpoints/pi05_base/params"),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=200,
            peak_lr=2e-5,
            decay_steps=20000,
            decay_lr=1e-6,
        ),
        num_train_steps=20000,  # ~10 epochs over 550 episodes @ batch 128; early-stop on val
        batch_size=128,
        save_interval=500,
        keep_period=500,
    ),'''
assert s.count(old_cfg_tail) == 1, "pi05_piper config tail anchor not unique/found"
s = s.replace(old_cfg_tail, new_cfg_tail)

p.write_text(s)

# ---- dump a unified diff for the record --------------------------------------
(W / "repos/FastWAM-RL/new-server-result/8/openpi.patch").write_bytes(
    subprocess.check_output(["git", "diff", "--", "src/openpi/training/config.py"], cwd=R)
)
print("OPENPI_CONFIG_PATCH_COMPLETE")
