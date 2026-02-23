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

"""TTVLASimulationClient - Adapter for running TT-VLA policies in simulation.

This module provides TTVLASimulationClient, which adapts TTVLAPolicy for use
in simulation environments without requiring a server. It provides methods
for getting actions and performing adaptation steps based on environment rewards.
"""

from typing import Any, Dict, List, Optional

import numpy as np

from gr00t.data.dataset import ModalityConfig
from gr00t.model.policy import BasePolicy
from gr00t.tt_vla.config import TTVLAConfig
from gr00t.tt_vla.tt_vla_policy import TTVLAPolicy


class TTVLASimulationClient(BasePolicy):
    """Client for running TT-VLA policies in simulation without a server.

    This class provides a local simulation interface for TTVLAPolicy, enabling
    direct policy execution and adaptation within simulation loops. It implements
    the BasePolicy interface for compatibility with existing simulation infrastructure.

    The client supports:
    - Direct action inference via get_action()
    - Reward-based adaptation via adaptation_step()
    - Episode reset to restore the prior policy

    Example:
        >>> from gr00t.tt_vla import TTVLAConfig
        >>> from gr00t.tt_vla.simulation_adapter import TTVLASimulationClient
        >>>
        >>> client = TTVLASimulationClient(
        ...     model_path="nvidia/GR00T-N1.5-3B",
        ...     embodiment_tag="gr1",
        ...     modality_config=modality_config,
        ...     modality_transform=modality_transform,
        ...     enable_adaptation=True,
        ... )
        >>>
        >>> # In simulation loop:
        >>> action = client.get_action(observations)
        >>> # Execute action in environment, get reward
        >>> metrics = client.adaptation_step(observations, action, reward)

    Attributes:
        policy: The underlying TTVLAPolicy instance.
        config: TTVLAConfig with adaptation hyperparameters.
        adaptation_history: List of adaptation metrics from each step.
    """

    def __init__(
        self,
        model_path: str,
        embodiment_tag: str,
        modality_config: Dict[str, ModalityConfig],
        modality_transform: Any,
        config: Optional[TTVLAConfig] = None,
        enable_adaptation: bool = True,
        kl_coefficient: float = 0.1,
        adaptation_lr: float = 1e-5,
        num_adaptation_steps: int = 1,
        device: str = "cuda",
        denoising_steps: int = 4,
    ):
        """Initialize TTVLASimulationClient.

        Args:
            model_path: Path to the model checkpoint directory or HuggingFace hub ID.
            embodiment_tag: The embodiment tag for the model.
            modality_config: The modality config for the model.
            modality_transform: The modality transform for the model.
            config: Optional TTVLAConfig. If provided, overrides individual parameters.
            enable_adaptation: Whether to enable test-time adaptation.
            kl_coefficient: KL divergence coefficient for adaptation.
            adaptation_lr: Learning rate for adaptation optimizer.
            num_adaptation_steps: Number of adaptation steps per reward signal.
            device: Device to run the model on (default: "cuda").
            denoising_steps: Number of denoising steps for the action head.
        """
        # Create or use provided config
        if config is not None:
            self.config = config
        else:
            self.config = TTVLAConfig(
                adaptation_enabled=enable_adaptation,
                kl_coefficient=kl_coefficient,
                learning_rate=adaptation_lr,
                num_adaptation_steps=num_adaptation_steps,
            )

        # Create the TTVLAPolicy
        self.policy = TTVLAPolicy(
            model_path=model_path,
            embodiment_tag=embodiment_tag,
            modality_config=modality_config,
            modality_transform=modality_transform,
            config=self.config,
            device=device,
            denoising_steps=denoising_steps,
        )

        # Track adaptation history
        self.adaptation_history: List[Dict[str, float]] = []
        self._episode_rewards: List[float] = []

    def get_action(self, observations: Dict[str, Any]) -> Dict[str, Any]:
        """Get action from the TT-VLA policy.

        This method performs inference using the current (potentially adapted)
        policy without performing adaptation updates.

        Args:
            observations: Dictionary of observations from the environment.
                Expected keys depend on the policy's modality config, typically
                including 'video.<camera>', 'state.<embodiment>', etc.
                Note: Handles the video key renaming for robocasa compatibility.

        Returns:
            Dictionary containing the predicted action, typically with action
            keys like 'action.left_arm', 'action.right_arm', etc.
        """
        # Handle video key renaming for robocasa compatibility
        if "video.ego_view_bg_crop_pad_res256_freq20" in observations:
            observations["video.ego_view"] = observations.pop(
                "video.ego_view_bg_crop_pad_res256_freq20"
            )

        return self.policy.get_action(observations)

    def get_modality_config(self) -> Dict[str, ModalityConfig]:
        """Get the modality config for the underlying policy.

        Returns:
            Dictionary mapping modality names to ModalityConfig objects.
        """
        return self.policy.get_modality_config()

    def adaptation_step(
        self,
        observations: Dict[str, Any],
        action: Dict[str, Any],
        reward: float,
    ) -> Dict[str, float]:
        """Perform an adaptation step based on environment reward.

        This method updates the policy based on the received reward using
        test-time reinforcement learning. Call this after executing an action
        in the environment and receiving a reward signal.

        Args:
            observations: Current observations from the environment.
            action: The action that was taken.
            reward: The scalar reward received from the environment.

        Returns:
            Dictionary containing optimization metrics:
                - 'policy_loss': Policy gradient loss value
                - 'kl_loss': KL divergence loss value
                - 'total_loss': Combined total loss
                - 'mean_reward': Mean reward (equals reward for single step)
        """
        # Store reward
        self._episode_rewards.append(reward)

        # Perform adaptation
        metrics = self.policy.adaptation_step(observations, action, reward)

        # Store metrics in history
        self.adaptation_history.append(metrics)

        return metrics

    def reset_episode(self) -> Dict[str, Any]:
        """Reset adaptation state for a new episode.

        This method resets the adapted policy back to the reference policy
        and clears episode-level tracking. Call this at the start of each
        new episode.

        Returns:
            Dictionary containing episode summary:
                - 'total_reward': Sum of rewards for the episode
                - 'num_steps': Number of steps in the episode
                - 'mean_kl': Mean KL divergence over the episode
        """
        # Compute episode summary
        episode_summary = {
            "total_reward": sum(self._episode_rewards) if self._episode_rewards else 0.0,
            "num_steps": len(self._episode_rewards),
            "mean_kl": 0.0,
        }

        # Compute mean KL if we have metrics
        if self.adaptation_history:
            kl_values = [m.get("kl_loss", 0.0) for m in self.adaptation_history]
            episode_summary["mean_kl"] = sum(kl_values) / len(kl_values) if kl_values else 0.0

        # Reset policy adaptation state
        self.policy.reset_adaptation()

        # Clear episode tracking
        self._episode_rewards = []
        self.adaptation_history = []

        return episode_summary

    def get_adaptation_stats(self) -> Dict[str, Any]:
        """Get statistics about the adaptation process.

        Returns:
            Dictionary containing:
                - 'num_adaptation_steps': Total number of adaptation steps taken
                - 'mean_policy_loss': Mean policy loss across all steps
                - 'mean_kl_loss': Mean KL divergence loss
                - 'total_reward': Sum of all rewards received
                - 'reward_history': List of rewards received
        """
        stats = {
            "num_adaptation_steps": len(self.adaptation_history),
            "mean_policy_loss": 0.0,
            "mean_kl_loss": 0.0,
            "total_reward": sum(self._episode_rewards),
            "reward_history": list(self._episode_rewards),
        }

        if self.adaptation_history:
            policy_losses = [m.get("policy_loss", 0.0) for m in self.adaptation_history]
            kl_losses = [m.get("kl_loss", 0.0) for m in self.adaptation_history]

            stats["mean_policy_loss"] = np.mean(policy_losses) if policy_losses else 0.0
            stats["mean_kl_loss"] = np.mean(kl_losses) if kl_losses else 0.0

        return stats

    @property
    def adaptation_enabled(self) -> bool:
        """Whether adaptation is currently enabled."""
        return self.config.adaptation_enabled

    @adaptation_enabled.setter
    def adaptation_enabled(self, value: bool) -> None:
        """Enable or disable adaptation."""
        self.config.adaptation_enabled = value

    @property
    def device(self) -> str:
        """Get the device the policy is running on."""
        return self.policy.device

    @property
    def denoising_steps(self) -> int:
        """Get the number of denoising steps."""
        return self.policy.denoising_steps

    @denoising_steps.setter
    def denoising_steps(self, value: int) -> None:
        """Set the number of denoising steps."""
        self.policy.denoising_steps = value
