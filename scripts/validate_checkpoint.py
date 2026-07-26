#!/usr/bin/env python3
# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Offline Gym→Lab HIMPPO checkpoint validation (no Isaac Sim required).

Checks that ``legged_gym/resources/weight/goalkeeper.pt`` (or any Lab
``model_*.pt``) loads into the Lab ``ActorCritic`` with matching shapes and
produces finite actions/values.
"""

from __future__ import annotations

import argparse
import sys

from goalkeeper.rl.utils.checkpoint import (
    GYM_REFERENCE_CKPT,
    format_validation_report,
    validate_actor_critic_checkpoint,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(GYM_REFERENCE_CKPT),
        help="Path to model_*.pt / goalkeeper.pt (default: Gym reference weight).",
    )
    parser.add_argument("--device", type=str, default="cpu", help="cpu or cuda:0")
    args = parser.parse_args()

    report = validate_actor_critic_checkpoint(args.checkpoint, device=args.device)
    print(format_validation_report(report))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
