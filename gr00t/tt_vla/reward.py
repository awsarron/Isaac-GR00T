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

"""Reward models for TT-VLA test-time adaptation.

This module provides abstract and concrete reward model implementations
for computing dense task progress signals during test-time adaptation.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

import numpy as np


class AbstractRewardModel(ABC):
    """Abstract base class for reward models used in TT-VLA adaptation.

    Reward models compute dense scalar rewards from observation-action-next_observation
    transitions to guide test-time policy adaptation.
    """

    @abstractmethod
    def compute_reward(
        self,
        obs: Dict[str, Any],
        action: Dict[str, Any],
        next_obs: Dict[str, Any],
    ) -> float:
        """Compute scalar reward for a transition.

        Args:
            obs: Current observation dictionary.
            action: Action taken by the policy.
            next_obs: Resulting observation after action execution.

        Returns:
            Scalar reward value for the transition.
        """
        raise NotImplementedError


class DistanceReward(AbstractRewardModel):
    """Reward model based on distance to goal states.

    Computes reward as negative distance change, encouraging progress toward goals.
    Positive reward when moving closer, negative when moving away.
    """

    def __init__(
        self,
        goal_key: str = "goal_position",
        state_key: str = "state",
        scale: float = 1.0,
    ):
        """Initialize DistanceReward.

        Args:
            goal_key: Key in observation dict for goal position.
            state_key: Key in observation dict for current state/position.
            scale: Scaling factor for the computed reward.
        """
        self.goal_key = goal_key
        self.state_key = state_key
        self.scale = scale

    def compute_reward(
        self,
        obs: Dict[str, Any],
        action: Dict[str, Any],
        next_obs: Dict[str, Any],
    ) -> float:
        """Compute reward based on distance change to goal.

        Args:
            obs: Current observation containing state and goal.
            action: Action taken (unused in distance reward).
            next_obs: Next observation containing new state.

        Returns:
            Scaled reward based on distance improvement.
        """
        goal = np.asarray(obs.get(self.goal_key, np.zeros(3)))
        current_pos = np.asarray(obs.get(self.state_key, np.zeros(3)))
        next_pos = np.asarray(next_obs.get(self.state_key, np.zeros(3)))

        current_dist = np.linalg.norm(goal - current_pos)
        next_dist = np.linalg.norm(goal - next_pos)

        # Positive reward for getting closer to goal
        distance_improvement = current_dist - next_dist
        return float(self.scale * distance_improvement)


class VLMTaskProgressReward(AbstractRewardModel):
    """Reward model using VLM to estimate task completion progress.

    Uses a vision-language model to assess task progress from visual
    observations and language task descriptions. This enables rich,
    semantically-aware reward signals for complex manipulation tasks.

    Note: This is a placeholder implementation. Full VLM integration
    requires the backbone model to be passed during initialization.
    """

    def __init__(
        self,
        task_description: Optional[str] = None,
        scale: float = 1.0,
    ):
        """Initialize VLMTaskProgressReward.

        Args:
            task_description: Natural language description of the task goal.
            scale: Scaling factor for the computed reward.
        """
        self.task_description = task_description
        self.scale = scale
        self._vlm_backbone = None

    def set_vlm_backbone(self, backbone: Any) -> None:
        """Set the VLM backbone for task progress estimation.

        Args:
            backbone: VLM backbone model (e.g., EagleBackbone).
        """
        self._vlm_backbone = backbone

    def compute_reward(
        self,
        obs: Dict[str, Any],
        action: Dict[str, Any],
        next_obs: Dict[str, Any],
    ) -> float:
        """Compute reward based on VLM-estimated task progress.

        Args:
            obs: Current observation with visual inputs.
            action: Action taken (may be used for action-aware rewards).
            next_obs: Next observation for progress comparison.

        Returns:
            Scaled reward based on estimated task progress change.

        Note:
            Returns 0.0 if VLM backbone is not set. Full implementation
            would use the VLM to compare task completion between obs
            and next_obs.
        """
        if self._vlm_backbone is None:
            # Placeholder: return zero reward when VLM not configured
            return 0.0

        # TODO: Implement VLM-based task progress estimation
        # 1. Extract visual features from obs and next_obs
        # 2. Query VLM with task_description to estimate completion
        # 3. Compute progress delta between states
        return 0.0
