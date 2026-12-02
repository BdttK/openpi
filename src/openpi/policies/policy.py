from collections.abc import Sequence
import logging
import pathlib
import time
from typing import Any, TypeAlias

import flax
import flax.traverse_util
import jax
import jax.numpy as jnp
import numpy as np
from openpi_client import base_policy as _base_policy
import torch
from typing_extensions import override

from openpi import transforms as _transforms
from openpi.models import model as _model
from openpi.shared import array_typing as at
from openpi.shared import nnx_utils

BasePolicy: TypeAlias = _base_policy.BasePolicy


class Policy(BasePolicy):
    def __init__(
        self,
        model: _model.BaseModel,
        *,
        rng: at.KeyArrayLike | None = None,
        transforms: Sequence[_transforms.DataTransformFn] = (),
        output_transforms: Sequence[_transforms.DataTransformFn] = (),
        sample_kwargs: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        pytorch_device: str = "cpu",
        is_pytorch: bool = False,
        rtc_action_transform: _transforms.DataTransformFn | None = None,
        rtc_supported: bool = False,
    ):
        """Initialize the Policy.

        Args:
            model: The model to use for action sampling.
            rng: Random number generator key for JAX models. Ignored for PyTorch models.
            transforms: Input data transformations to apply before inference.
            output_transforms: Output data transformations to apply after inference.
            sample_kwargs: Additional keyword arguments to pass to model.sample_actions.
            metadata: Additional metadata to store with the policy.
            pytorch_device: Device to use for PyTorch models (e.g., "cpu", "cuda:0").
                          Only relevant when is_pytorch=True.
            is_pytorch: Whether the model is a PyTorch model. If False, assumes JAX model.
            rtc_action_transform: Maps raw client-space action prefixes to the normalized
                model action space (normally the serving `Normalize` transform).
            rtc_supported: Whether `infer` accepts a request-level "rtc" block.
        """
        self._model = model
        self._input_transform = _transforms.compose(transforms)
        self._output_transform = _transforms.compose(output_transforms)
        self._sample_kwargs = sample_kwargs or {}
        self._metadata = metadata or {}
        self._is_pytorch_model = is_pytorch
        self._pytorch_device = pytorch_device
        self._rtc_action_transform = rtc_action_transform
        self._rtc_supported = rtc_supported

        if self._is_pytorch_model:
            self._model = self._model.to(pytorch_device)
            self._model.eval()
            self._sample_actions = model.sample_actions
        else:
            # JAX model setup
            self._sample_actions = nnx_utils.module_jit(model.sample_actions)
            self._rng = rng or jax.random.key(0)

    @override
    def infer(self, obs: dict, *, noise: np.ndarray | None = None) -> dict:  # type: ignore[misc]
        # Real-time chunking: the client may attach an `"rtc"` block describing the
        # actions it will execute while this request is in flight. Strip it before the
        # input transforms so it never reaches Observation.from_dict.
        rtc = obs["rtc"] if isinstance(obs, dict) and "rtc" in obs else None
        if rtc is not None:
            obs = {key: value for key, value in obs.items() if key != "rtc"}
        # Make a copy since transformations may modify the inputs in place.
        inputs = jax.tree.map(lambda x: x, obs)
        inputs = self._input_transform(inputs)
        if not self._is_pytorch_model:
            # Make a batch and convert to jax.Array.
            inputs = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)
            self._rng, sample_rng_or_pytorch_device = jax.random.split(self._rng)
        else:
            # Convert inputs to PyTorch tensors and move to correct device
            inputs = jax.tree.map(lambda x: torch.from_numpy(np.array(x)).to(self._pytorch_device)[None, ...], inputs)
            sample_rng_or_pytorch_device = self._pytorch_device

        # Prepare kwargs for sample_actions
        sample_kwargs = dict(self._sample_kwargs)
        if noise is not None:
            noise = torch.from_numpy(noise).to(self._pytorch_device) if self._is_pytorch_model else jnp.asarray(noise)

            if noise.ndim == 2:  # If noise is (action_horizon, action_dim), add batch dimension
                noise = noise[None, ...]  # Make it (1, action_horizon, action_dim)
            sample_kwargs["noise"] = noise

        rtc_info = None
        if rtc is not None:
            rtc_kwargs = self._prepare_rtc_kwargs(rtc)
            for key, value in rtc_kwargs.items():
                if isinstance(value, np.ndarray):
                    value = (
                        torch.from_numpy(value).to(self._pytorch_device)
                        if self._is_pytorch_model
                        else jnp.asarray(value)
                    )
                sample_kwargs[key] = value
            rtc_info = {
                "prefix_len": int(np.count_nonzero(rtc_kwargs["prefix_mask"])),
                "guidance_weight": rtc_kwargs["guidance_weight"],
            }

        observation = _model.Observation.from_dict(inputs)
        start_time = time.monotonic()
        outputs = {
            "state": inputs["state"],
            "actions": self._sample_actions(sample_rng_or_pytorch_device, observation, **sample_kwargs),
        }
        model_time = time.monotonic() - start_time
        if self._is_pytorch_model:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...].detach().cpu()), outputs)
        else:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...]), outputs)

        outputs = self._output_transform(outputs)
        outputs["policy_timing"] = {
            "infer_ms": model_time * 1000,
        }
        if rtc_info is not None:
            outputs["rtc"] = {"enabled": True, **rtc_info}
        return outputs

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata

    @property
    def rtc_supported(self) -> bool:
        return self._rtc_supported

    def _model_action_shape(self) -> tuple[int, int]:
        if self._is_pytorch_model:
            return int(self._model.config.action_horizon), int(self._model.config.action_dim)
        return int(self._model.action_horizon), int(self._model.action_dim)

    def _prepare_rtc_kwargs(self, rtc: dict) -> dict[str, Any]:
        """Normalize a client RTC prefix and turn it into fixed-shape sampler kwargs."""
        if not self._rtc_supported:
            raise ValueError(
                "RTC was requested but this policy/model does not support prefix conditioning; "
                "only pi0 / pi0.5 flow-matching checkpoints do."
            )
        if self._rtc_action_transform is None:
            raise ValueError("RTC was requested but no action normalization transform is configured.")
        if "action_prefix" not in rtc:
            raise ValueError("RTC request is missing 'action_prefix'")
        prefix = np.asarray(rtc["action_prefix"], dtype=np.float32)
        if prefix.ndim != 2:
            raise ValueError(f"RTC 'action_prefix' must be 2D (steps, action_dim), got {prefix.shape}")
        horizon, action_dim = self._model_action_shape()
        prefix_len = int(rtc.get("prefix_len", len(prefix)))
        prefix_len = max(0, min(prefix_len, len(prefix), horizon))
        guidance = float(rtc.get("guidance_weight", 0.5))
        if not 0.0 <= guidance <= 1.0:
            raise ValueError(f"RTC 'guidance_weight' must be in [0, 1], got {guidance}")

        prefix_buf = np.zeros((1, horizon, action_dim), dtype=np.float32)
        mask = np.zeros((1, horizon), dtype=np.float32)
        if prefix_len > 0:
            normalized = np.asarray(
                self._rtc_action_transform({"actions": prefix[:prefix_len]})["actions"], dtype=np.float32
            )
            if normalized.ndim != 2 or normalized.shape[0] != prefix_len:
                raise ValueError(f"RTC prefix transform returned unexpected shape {normalized.shape}")
            if normalized.shape[-1] > action_dim:
                raise ValueError(
                    f"RTC prefix has {normalized.shape[-1]} dims, model action_dim is {action_dim}"
                )
            prefix_buf[0, :prefix_len, : normalized.shape[-1]] = normalized
            mask[0, :prefix_len] = 1.0
        return {
            "action_prefix": prefix_buf,
            "prefix_mask": mask,
            "guidance_weight": guidance,
        }


class PolicyRecorder(_base_policy.BasePolicy):
    """Records the policy's behavior to disk."""

    def __init__(self, policy: _base_policy.BasePolicy, record_dir: str):
        self._policy = policy

        logging.info(f"Dumping policy records to: {record_dir}")
        self._record_dir = pathlib.Path(record_dir)
        self._record_dir.mkdir(parents=True, exist_ok=True)
        self._record_step = 0

    @override
    def infer(self, obs: dict) -> dict:  # type: ignore[misc]
        results = self._policy.infer(obs)

        data = {"inputs": obs, "outputs": results}
        data = flax.traverse_util.flatten_dict(data, sep="/")

        output_path = self._record_dir / f"step_{self._record_step}"
        self._record_step += 1

        np.save(output_path, np.asarray(data))
        return results
