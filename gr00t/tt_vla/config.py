# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Configuration dataclass for TT-VLA test-time adaptation."""

from dataclasses import dataclass


@dataclass
class TTVLAConfig:
    """Configuration for TT-VLA test-time policy adaptation.

    Attributes:
        adaptation_lr: Learning rate for policy adaptation gradient updates.
        kl_coefficient: Weight for KL divergence constraint to preserve prior behavior.
        num_adaptation_steps: Number of gradient steps per action during adaptation.
        reward_scale: Scaling factor applied to computed rewards.
        adaptation_enabled: Whether test-time adaptation is enabled.
        freeze_backbone: Whether to freeze the VLM backbone during adaptation.
    """

    adaptation_lr: float = 1e-5
    kl_coefficient: float = 0.1
    num_adaptation_steps: int = 1
    reward_scale: float = 1.0
    adaptation_enabled: bool = True
    freeze_backbone: bool = True
