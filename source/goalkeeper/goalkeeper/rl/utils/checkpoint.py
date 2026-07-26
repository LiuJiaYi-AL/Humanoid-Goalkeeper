# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Checkpoint load / shape validation helpers for Gym ↔ Lab HIMPPO weights."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from goalkeeper.assets.paths import REPO_ROOT
from goalkeeper.rl.modules.actor_critic import ActorCritic

# Architecture matching G129 / Isaac-Goalkeeper-Direct-v0.
DEFAULT_ARCH = {
    "num_actor_obs": 960,
    "num_critic_obs": 113,
    "num_one_step_obs": 96,
    "actor_history_length": 10,
    "num_actions": 29,
    "actor_hidden_dims": [512, 256, 256],
    "critic_hidden_dims": [512, 256, 256],
    "activation": "elu",
    "init_noise_std": 1.0,
}

GYM_REFERENCE_CKPT = REPO_ROOT / "legged_gym" / "resources" / "weight" / "goalkeeper.pt"


def load_checkpoint_dict(path: str | Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def build_actor_critic(arch: dict[str, Any] | None = None, device: str | torch.device = "cpu") -> ActorCritic:
    cfg = {**DEFAULT_ARCH, **(arch or {})}
    model = ActorCritic(
        num_actor_obs=cfg["num_actor_obs"],
        num_critic_obs=cfg["num_critic_obs"],
        num_one_step_obs=cfg["num_one_step_obs"],
        actor_history_length=cfg["actor_history_length"],
        num_actions=cfg["num_actions"],
        actor_hidden_dims=list(cfg["actor_hidden_dims"]),
        critic_hidden_dims=list(cfg["critic_hidden_dims"]),
        activation=cfg["activation"],
        init_noise_std=cfg["init_noise_std"],
    )
    return model.to(device)


def validate_actor_critic_checkpoint(
    path: str | Path,
    arch: dict[str, Any] | None = None,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Load a Gym/Lab ``model_*.pt`` into Lab ``ActorCritic`` and smoke-test forward.

    Returns a report dict (does not raise on soft mismatches; ``ok`` is False then).
    """
    path = Path(path)
    report: dict[str, Any] = {
        "path": str(path),
        "ok": False,
        "keys": [],
        "iter": None,
        "has_amp": False,
        "has_optimizer": False,
        "missing_keys": [],
        "unexpected_keys": [],
        "action_shape": None,
        "value_shape": None,
        "finite_actions": None,
        "finite_values": None,
        "notes": [],
    }
    ckpt = load_checkpoint_dict(path, map_location=device)
    if not isinstance(ckpt, dict) or "model_state_dict" not in ckpt:
        report["notes"].append("Checkpoint is not a HIMPPO dict with model_state_dict.")
        return report

    report["keys"] = sorted(ckpt.keys())
    report["iter"] = ckpt.get("iter")
    report["has_amp"] = "amp_state_dict" in ckpt
    report["has_optimizer"] = "optimizer_state_dict" in ckpt
    if not report["has_amp"]:
        report["notes"].append(
            "No amp_state_dict (typical of the shipped Gym goalkeeper.pt). "
            "Policy eval works; AMP discriminators stay randomly initialized if training resumes."
        )

    import contextlib
    import io

    # ActorCritic prints MLP summaries on construct; keep validation output readable.
    with contextlib.redirect_stdout(io.StringIO()):
        model = build_actor_critic(arch, device=device)
    missing, unexpected = model.load_state_dict(ckpt["model_state_dict"], strict=False)
    report["missing_keys"] = list(missing)
    report["unexpected_keys"] = list(unexpected)

    cfg = {**DEFAULT_ARCH, **(arch or {})}
    with torch.inference_mode():
        obs = torch.zeros(2, cfg["num_actor_obs"], device=device)
        critic = torch.zeros(2, cfg["num_critic_obs"], device=device)
        actions = model.act_inference(obs)
        values = model.evaluate(critic)
    report["action_shape"] = tuple(actions.shape)
    report["value_shape"] = tuple(values.shape)
    report["finite_actions"] = bool(torch.isfinite(actions).all().item())
    report["finite_values"] = bool(torch.isfinite(values).all().item())
    report["ok"] = (
        len(report["missing_keys"]) == 0
        and len(report["unexpected_keys"]) == 0
        and report["finite_actions"]
        and report["finite_values"]
        and report["action_shape"] == (2, cfg["num_actions"])
    )
    if report["ok"]:
        report["notes"].append("Gym/Lab ActorCritic state_dict is shape-compatible.")
    return report


def format_validation_report(report: dict[str, Any]) -> str:
    lines = [
        f"checkpoint: {report['path']}",
        f"ok: {report['ok']}",
        f"iter: {report['iter']}",
        f"keys: {report['keys']}",
        f"has_amp: {report['has_amp']}  has_optimizer: {report['has_optimizer']}",
        f"missing: {report['missing_keys']}",
        f"unexpected: {report['unexpected_keys']}",
        f"action_shape: {report['action_shape']}  value_shape: {report['value_shape']}",
        f"finite_actions: {report['finite_actions']}  finite_values: {report['finite_values']}",
    ]
    for note in report.get("notes", []):
        lines.append(f"note: {note}")
    return "\n".join(lines)
