"""Numerical checks for the RTC (real-time chunking) sampler helpers.

These tests do not instantiate the model; they verify the inpainting/guidance update
rule that `Pi0.sample_actions` applies at every denoising step.
"""

import jax.numpy as jnp
import numpy as np

from openpi.models.pi0 import rtc_guide_velocity, rtc_inpaint_actions


def _euler_rtc(prefix: np.ndarray, mask: np.ndarray, beta: float, v_pred_value: float, steps: int = 10):
    noise = jnp.asarray(np.linspace(-1.0, 1.0, prefix.size, dtype=np.float32).reshape(prefix.shape))
    prefix_j = jnp.asarray(prefix, dtype=jnp.float32)
    mask_j = jnp.asarray(mask, dtype=jnp.float32)[..., None]
    x = noise
    time = 1.0
    dt = -1.0 / steps
    for _ in range(steps):
        model_input = rtc_inpaint_actions(x, noise, prefix_j, mask_j, time)
        # Model output is a constant velocity everywhere, independent of its input.
        v_pred = jnp.full_like(model_input, v_pred_value)
        v = rtc_guide_velocity(v_pred, noise, prefix_j, mask_j, beta)
        x = x + dt * v
        time += dt
    return np.asarray(x)


def test_hard_rtc_reproduces_prefix_exactly():
    prefix = np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]], dtype=np.float32)
    mask = np.array([1.0, 1.0, 0.0], dtype=np.float32)
    out = _euler_rtc(prefix, mask, beta=1.0, v_pred_value=5.0)
    np.testing.assert_allclose(out[:2], prefix[:2], atol=1e-5)
    # Unconditioned step is driven only by the (fake) model velocity.
    noise = np.linspace(-1.0, 1.0, prefix.size, dtype=np.float32).reshape(prefix.shape)
    np.testing.assert_allclose(out[2], noise[2] - 5.0, atol=1e-5)


def test_zero_guidance_ignores_prefix_velocity():
    prefix = np.full((4, 2), 0.7, dtype=np.float32)
    mask = np.ones(4, dtype=np.float32)
    out = _euler_rtc(prefix, mask, beta=0.0, v_pred_value=-2.0)
    noise = np.linspace(-1.0, 1.0, prefix.size, dtype=np.float32).reshape(prefix.shape)
    np.testing.assert_allclose(out, noise + 2.0, atol=1e-5)


def test_partial_guidance_interpolates_velocities():
    prefix = np.zeros((2, 1), dtype=np.float32)
    mask = np.ones(2, dtype=np.float32)
    noise = jnp.asarray(np.array([[1.0], [1.0]], dtype=np.float32))
    mask_j = jnp.asarray(mask, dtype=jnp.float32)[..., None]
    v_pred = jnp.full_like(noise, -1.0)
    v = rtc_guide_velocity(v_pred, noise, jnp.asarray(prefix), mask_j, 0.25)
    # v_known = noise - prefix = 1; v = -1 + 0.25 * (1 - (-1)) = -0.5
    np.testing.assert_allclose(np.asarray(v), np.full_like(np.asarray(noise), -0.5), atol=1e-6)


def _bare_policy(action_horizon: int = 8, action_dim: int = 32, rtc_supported: bool = True):
    from types import SimpleNamespace

    from openpi import transforms
    from openpi.policies.policy import Policy
    from openpi.shared.normalize import NormStats

    policy = Policy.__new__(Policy)
    policy._rtc_supported = rtc_supported
    policy._rtc_action_transform = transforms.Normalize(
        {"actions": NormStats(mean=np.zeros(14, dtype=np.float32), std=np.ones(14, dtype=np.float32))}
    )
    policy._is_pytorch_model = False
    policy._model = SimpleNamespace(action_horizon=action_horizon, action_dim=action_dim)
    return policy


def test_policy_prepares_normalized_padded_prefix():
    policy = _bare_policy()
    prefix = np.ones((3, 14), dtype=np.float32)
    kwargs = policy._prepare_rtc_kwargs(
        {"action_prefix": prefix, "prefix_len": 3, "guidance_weight": 0.5}
    )
    np.testing.assert_allclose(kwargs["action_prefix"][0, :3, :14], prefix, atol=1e-5)
    np.testing.assert_allclose(kwargs["action_prefix"][0, 3:], 0.0)
    np.testing.assert_allclose(kwargs["prefix_mask"], np.array([[1, 1, 1, 0, 0, 0, 0, 0]], np.float32))
    assert kwargs["guidance_weight"] == 0.5


def test_policy_rejects_rtc_when_unsupported():
    policy = _bare_policy(rtc_supported=False)
    with np.testing.assert_raises(ValueError):
        policy._prepare_rtc_kwargs({"action_prefix": np.zeros((2, 14), np.float32)})
