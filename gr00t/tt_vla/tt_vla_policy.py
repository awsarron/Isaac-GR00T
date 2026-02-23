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

"""TTVLAPolicy - Main user-facing policy class for test-time VLA adaptation.

This module provides the TTVLAPolicy class that integrates test-time reinforcement
learning into the standard Gr00tPolicy inference flow.
"""

from contextlib import contextmanager
from typing import Any, Callable, Dict, Iterator, Optional, Union

import torch

from gr00t.data.dataset import ModalityConfig
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.transform.base import ComposedModalityTransform
from gr00t.model.policy import Gr00tPolicy
from gr00t.tt_vla.config import TTVLAConfig
from gr00t.tt_vla.optimizer import TTRLOptimizer
from gr00t.tt_vla.policy_adapter import TTVLAPolicyAdapter
from gr00t.tt_vla.reward import AbstractRewardModel


class TTVLAPolicy:
    """Main user-facing policy for test-time VLA adaptation.

    TTVLAPolicy wraps a Gr00tPolicy and integrates test-time reinforcement learning
    for online policy adaptation. It provides both standard inference and adaptive
    inference methods, along with controls for managing the adaptation process.

    The policy uses:
    - TTVLAPolicyAdapter: Maintains reference and adapted action heads
    - TTRLOptimizer: Performs REINFORCE-style policy gradient updates
    - AbstractRewardModel: Computes dense rewards for adaptation

    Example:
        >>> policy = TTVLAPolicy(
        ...     model_path="nvidia/GR00T-N1.5-3B",
        ...     embodiment_tag="new_embodiment",
        ...     modality_config=modality_config,
        ...     modality_transform=modality_transform,
        ... )
        >>> action = policy.get_action(observations)  # Standard inference
        >>> action = policy.get_action_with_adaptation(observations, reward=0.5)  # Adaptive

    Attributes:
        policy: The underlying Gr00tPolicy instance.
        adapter: TTVLAPolicyAdapter wrapping the policy for adaptation.
        optimizer: TTRLOptimizer for policy gradient updates.
        config: TTVLAConfig with adaptation hyperparameters.
        reward_model: Optional reward model for computing adaptation rewards.
    """

    def __init__(
        self,
        model_path: str,
        embodiment_tag: Union[str, EmbodimentTag],
        modality_config: Dict[str, ModalityConfig],
        modality_transform: ComposedModalityTransform,
        config: Optional[TTVLAConfig] = None,
        reward_model: Optional[AbstractRewardModel] = None,
        device: str = "cuda",
        denoising_steps: Optional[int] = None,
    ):
        """Initialize TTVLAPolicy.

        Args:
            model_path: Path to the model checkpoint directory or HuggingFace hub ID.
            embodiment_tag: The embodiment tag for the model.
            modality_config: The modality config for the model.
            modality_transform: The modality transform for the model.
            config: TTVLAConfig with adaptation hyperparameters. If None, uses defaults.
            reward_model: Optional reward model for computing adaptation rewards.
            device: Device to run the model on (default: "cuda").
            denoising_steps: Number of denoising steps for the action head.
        """
        # Use default config if none provided
        self.config = config if config is not None else TTVLAConfig()

        # Create the underlying Gr00tPolicy
        self.policy = Gr00tPolicy(
            model_path=model_path,
            embodiment_tag=embodiment_tag,
            modality_config=modality_config,
            modality_transform=modality_transform,
            denoising_steps=denoising_steps,
            device=device,
        )

        # Create the policy adapter for adaptation
        self.adapter = TTVLAPolicyAdapter(
            policy=self.policy,
            config=self.config,
        )

        # Create the optimizer for policy gradient updates
        self.optimizer = TTRLOptimizer(
            config=self.config,
            policy_adapter=self.adapter,
        )

        # Store the reward model
        self.reward_model = reward_model

        # Track last observations for reward computation
        self._last_observations: Optional[Dict[str, Any]] = None
        self._last_action: Optional[Dict[str, Any]] = None

    def get_action(self, observations: Dict[str, Any]) -> Dict[str, Any]:
        """Get action from the policy without adaptation.

        This method performs standard inference using the adapted action head
        but does not perform any gradient updates.

        Args:
            observations: Dictionary of observations from the environment.
                Expected keys depend on the policy's modality config, typically
                including 'video.<camera>', 'state.<embodiment>', etc.

        Returns:
            Dictionary containing the predicted action, typically with key
            'action' containing a numpy array of shape (action_horizon, action_dim).
        """
        return self.adapter.get_action(observations)

    def get_action_with_adaptation(
        self,
        observations: Dict[str, Any],
        reward: Optional[float] = None,
        reward_fn: Optional[
            Callable[[Dict[str, Any], Dict[str, Any], Dict[str, Any]], float]
        ] = None,
    ) -> Dict[str, Any]:
        """Get action with optional test-time adaptation.

        This method gets an action from the adapted policy and optionally performs
        gradient-based adaptation based on the provided reward signal.

        Args:
            observations: Dictionary of observations from the environment.
            reward: Optional scalar reward for the previous action. If provided and
                adaptation is enabled, triggers a policy gradient update.
            reward_fn: Optional callable that computes reward from
                (prev_obs, action, curr_obs). Used if reward is not provided.

        Returns:
            Dictionary containing the predicted action.
        """
        # Compute reward if we have previous observations and a reward signal
        computed_reward = reward
        if computed_reward is None and reward_fn is not None:
            if self._last_observations is not None and self._last_action is not None:
                computed_reward = reward_fn(
                    self._last_observations, self._last_action, observations
                )
        elif computed_reward is None and self.reward_model is not None:
            if self._last_observations is not None and self._last_action is not None:
                computed_reward = self.reward_model.compute_reward(
                    self._last_observations, self._last_action, observations
                )

        # Perform adaptation if enabled and reward is available
        if self.config.adaptation_enabled and computed_reward is not None:
            # Convert reward to tensor
            device = self.adapter.device
            dtype = self.adapter.dtype
            reward_tensor = torch.tensor([computed_reward], device=device, dtype=dtype)

            # For REINFORCE, we need log_probs. Since flow matching doesn't provide
            # explicit log_probs, we use a placeholder (constant log_prob = 0 means
            # the gradient is just the reward-weighted gradient)
            log_probs = torch.zeros_like(reward_tensor)

            # Perform adaptation step(s)
            for _ in range(self.config.num_adaptation_steps):
                self.optimizer.step(
                    rewards=reward_tensor,
                    log_probs=log_probs,
                )

        # Get action from adapted policy
        action = self.adapter.get_action(observations)

        # Store for next step's reward computation
        self._last_observations = observations
        self._last_action = action

        return action

    def reset_adaptation(self) -> None:
        """Reset the adapted policy to match the reference policy.

        This restores the adapted action head weights to the frozen reference
        weights and resets the optimizer state. Call this between episodes
        or when switching tasks to start with a fresh policy.
        """
        self.adapter.reset_adaptation()
        self.optimizer.reset()
        self._last_observations = None
        self._last_action = None

    def set_reward_model(self, reward_model: AbstractRewardModel) -> None:
        """Set or update the internal reward model.

        Args:
            reward_model: The reward model to use for computing adaptation rewards.
        """
        self.reward_model = reward_model

    def adaptation_step(
        self,
        observations: Dict[str, Any],
        action: Dict[str, Any],
        reward: float,
    ) -> Dict[str, float]:
        """Perform a manual adaptation step.

        This method provides fine-grained control over adaptation for simulation
        loops where rewards come from the environment rather than a reward model.

        Args:
            observations: Current observations (used for KL computation context).
            action: The action that was taken (for logging/context).
            reward: The scalar reward received for the action.

        Returns:
            Dictionary containing optimization metrics:
                - 'policy_loss': Policy gradient loss value
                - 'kl_loss': KL divergence loss value
                - 'total_loss': Combined total loss
                - 'mean_reward': Mean reward (equals reward for single step)
        """
        if not self.config.adaptation_enabled:
            return {
                "policy_loss": 0.0,
                "kl_loss": 0.0,
                "total_loss": 0.0,
                "mean_reward": reward,
            }

        device = self.adapter.device
        dtype = self.adapter.dtype

        # Convert reward to tensor
        reward_tensor = torch.tensor([reward], device=device, dtype=dtype)

        # Placeholder log_probs for REINFORCE
        log_probs = torch.zeros_like(reward_tensor)

        # Perform optimization step
        metrics = self.optimizer.step(
            rewards=reward_tensor,
            log_probs=log_probs,
        )

        return metrics

    @contextmanager
    def adaptation_context(self, enabled: bool = True) -> Iterator[None]:
        """Context manager to temporarily enable or disable adaptation.

        This allows temporarily changing the adaptation state within a block,
        automatically restoring the original state upon exit.

        Args:
            enabled: Whether adaptation should be enabled within the context.

        Yields:
            None

        Example:
            >>> with policy.adaptation_context(enabled=False):
            ...     # Adaptation disabled here
            ...     action = policy.get_action_with_adaptation(obs, reward=0.5)
            >>> # Adaptation state restored to original
        """
        original_enabled = self.config.adaptation_enabled
        self.config.adaptation_enabled = enabled
        try:
            yield
        finally:
            self.config.adaptation_enabled = original_enabled

    def get_modality_config(self) -> Dict[str, ModalityConfig]:
        """Get the modality config for the underlying policy.

        Returns:
            Dictionary mapping modality names to ModalityConfig objects.
        """
        return self.policy.get_modality_config()

    @property
    def modality_config(self) -> Dict[str, ModalityConfig]:
        """Get the modality config for the underlying policy."""
        return self.policy.modality_config

    @property
    def modality_transform(self) -> ComposedModalityTransform:
        """Get the modality transform for the underlying policy."""
        return self.policy.modality_transform

    @property
    def embodiment_tag(self) -> EmbodimentTag:
        """Get the embodiment tag for the underlying policy."""
        return self.policy.embodiment_tag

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
