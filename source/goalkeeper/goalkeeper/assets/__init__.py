# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Robot and object asset configurations for the goalkeeper task."""

from .ball_cfg import BALL_CFG, BALL_MASS, BALL_RADIUS
from .g1_cfg import (
    G1_DEFAULT_JOINT_POS,
    G1_FOOT_SOLE_OFFSET_Z,
    G1_GOALKEEPER_CFG,
    G1_INIT_JOINT_POS,
    G1_INIT_ROOT_Z,
    G1_JOINT_NAMES,
    damping_for_joint,
    stiffness_for_joint,
)

__all__ = [
    "BALL_CFG",
    "BALL_MASS",
    "BALL_RADIUS",
    "G1_DEFAULT_JOINT_POS",
    "G1_FOOT_SOLE_OFFSET_Z",
    "G1_GOALKEEPER_CFG",
    "G1_INIT_JOINT_POS",
    "G1_INIT_ROOT_Z",
    "G1_JOINT_NAMES",
    "damping_for_joint",
    "stiffness_for_joint",
]
