"""Noise models of the get up observations."""

from __future__ import annotations

from isaaclab.utils.noise import GaussianNoiseCfg, NoiseModelWithAdditiveBiasCfg


def additive_bias_noise(noise_std: float, bias_std: float) -> NoiseModelWithAdditiveBiasCfg:
    """Gaussian noise every step plus a gaussian bias sampled at reset (one per observation component)."""
    return NoiseModelWithAdditiveBiasCfg(
        noise_cfg=GaussianNoiseCfg(mean=0.0, std=noise_std, operation="add"),
        bias_noise_cfg=GaussianNoiseCfg(mean=0.0, std=bias_std, operation="abs"),
        sample_bias_per_component=True,
    )
