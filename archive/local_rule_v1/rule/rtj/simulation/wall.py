"""A directional response to the wall, conditional on the predicted motion."""
import numpy as np


def attenuate(velocity, inward, gain):
    """Scale only the outward component. The masked inward normal is zero off the wall."""
    if not 0 <= gain <= 1:
        raise ValueError("Outward gain must be between zero and one")
    toward = np.maximum(0., -np.sum(velocity * inward, axis=-1, keepdims=True))
    return velocity + (1. - gain) * toward * inward


def estimate_gain(proposal, target, inward):
    """Bounded least squares for a single slope through the origin."""
    x = np.maximum(0., -np.sum(proposal * inward, axis=-1))
    y = -np.sum(target * inward, axis=-1)
    denom = np.sum(x * x)
    if denom <= 0 or not np.isfinite(denom + np.sum(x*y)):
        raise ValueError("Need finite training data with outward motion near the wall")
    return float(np.clip(np.sum(x * y) / denom, 0., 1.))
