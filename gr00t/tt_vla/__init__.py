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

"""TT-VLA: Test-Time Vision-Language-Action adaptation module.

This module provides test-time reinforcement learning capabilities for VLA policies,
enabling online adaptation during inference using dense reward signals.
"""

from gr00t.tt_vla.config import TTVLAConfig
from gr00t.tt_vla.optimizer import TTRLOptimizer
from gr00t.tt_vla.policy_adapter import TTVLAPolicyAdapter
from gr00t.tt_vla.reward import AbstractRewardModel, DistanceReward, VLMTaskProgressReward
from gr00t.tt_vla.simulation_adapter import TTVLASimulationClient
from gr00t.tt_vla.tt_vla_policy import TTVLAPolicy

__all__ = [
    "TTVLAConfig",
    "TTVLAPolicy",
    "TTVLASimulationClient",
    "TTRLOptimizer",
    "TTVLAPolicyAdapter",
    "AbstractRewardModel",
    "DistanceReward",
    "VLMTaskProgressReward",
]
