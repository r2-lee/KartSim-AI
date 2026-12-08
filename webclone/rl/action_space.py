"""Driving action IDs and compatibility with the original three-choice steering head."""
import math

import numpy as np

LEGACY_HEADS = [3, 3, 2, 2, 2]
HEADS = [4, 3, 2, 2, 2]  # steer(none,left,right,both), accel(none,up,down), drift, booster, exceed
N_ACTIONS = 96


def encode_actions(choices):
    """Keep IDs 0..71; use 72..95 for both-direction chords. Accept an array ending in five heads."""
    a = np.asarray(choices)
    steer, accel, drift, boost, exceed = np.moveaxis(a, -1, 0)
    old = steer + 3 * accel + 9 * drift + 18 * boost + 36 * exceed
    both = 72 + accel + 3 * drift + 6 * boost + 12 * exceed
    return np.where(steer == 3, both, old).astype(np.uint8)


def decode_action(action):
    if not 0 <= action < N_ACTIONS or int(action) != action:
        raise ValueError(f"invalid driving action {action}")
    if action >= 72:
        chord = action - 72
        return [3, chord % 3, chord // 3 % 2, chord // 6 % 2, chord // 12 % 2]
    return [action % 3, action // 3 % 3, action // 9 % 2, action // 18 % 2, action // 36 % 2]


def checkpoint_heads(checkpoint):
    rows = checkpoint["policy"]["actor.4.bias"].shape[0]
    heads = list(checkpoint.get("heads") or [rows - sum(HEADS[1:]), *HEADS[1:]])
    if heads not in (LEGACY_HEADS, HEADS) or sum(heads) != rows:
        raise ValueError(f"unsupported policy action heads {heads} ({rows} outputs)")
    return heads


def policy_weights(checkpoint, heads, expand=False):
    """Expand only the actor's steering head; leave the trunk, critic and normaliser untouched.

    Copy the 'none' logit minus log(100) for the new choice. It is always below an
    existing choice, preserving deterministic decisions while allowing <=1% new-action exploration.
    Initialising a new run resets Adam; resuming a run must keep its original head sizes.
    """
    previous = checkpoint_heads(checkpoint)
    weights = checkpoint["policy"]
    if previous == list(heads):
        return weights
    if not expand or previous != LEGACY_HEADS or list(heads) != HEADS:
        raise ValueError(f"cannot load action heads {previous} as {heads}; use --init with a new run to expand steering")
    updated = dict(weights)
    for suffix in ("weight", "bias"):
        key = f"actor.4.{suffix}"
        old = weights[key]
        new = old.new_empty((old.shape[0] + 1, *old.shape[1:]))
        new[:3], new[4:], new[3] = old[:3], old[3:], old[0]
        if suffix == "bias":
            new[3] -= math.log(100)
        updated[key] = new
    return updated


def observation_weights(weights, obs_dim, expand=False):
    """Load the current observation contract; --init may pad an older prefix with zero inputs.

    The reference-line inputs are appended after the existing 87, so an old 87-input
    policy is exactly the new policy with the new columns disabled.  Padding the first
    layer with zeros keeps the old function unchanged while the new inputs warm up.
    """
    old_dim = len(weights["obs_mean"])
    if old_dim == obs_dim:
        return weights
    if not expand or old_dim > obs_dim:
        raise ValueError(f"cannot load {old_dim} observations as {obs_dim} inputs")
    updated = dict(weights)
    for key in ("actor.0.weight", "critic.0.weight"):
        old = weights[key]
        new = old.new_zeros((old.shape[0], obs_dim))
        new[:, :old_dim] = old
        updated[key] = new
    old_mean, old_var = weights["obs_mean"], weights["obs_var"]
    mean = old_mean.new_zeros(obs_dim); mean[:old_dim] = old_mean
    var = old_var.new_ones(obs_dim); var[:old_dim] = old_var
    updated["obs_mean"], updated["obs_var"] = mean, var
    return updated
