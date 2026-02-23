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

"""Test-time RL optimizer for TT-VLA policy adaptation.

This module provides the TTRLOptimizer class that implements REINFORCE-style
policy gradient updates with KL divergence constraints for test-time adaptation.
"""

from typing import Any, Dict

import torch

from gr00t.tt_vla.config import TTVLAConfig
from gr00t.tt_vla.policy_adapter import TTVLAPolicyAdapter


class TTRLOptimizer:
    """Test-time RL optimizer for policy gradient updates.

    This optimizer implements REINFORCE-style policy gradient updates with
    KL divergence constraints to keep the adapted policy close to the reference
    (prior preservation). It uses Adam optimizer for efficient gradient-based
    adaptation of the policy action head.

    Attributes:
        config: TTVLAConfig with adaptation hyperparameters.
        policy_adapter: TTVLAPolicyAdapter wrapping the policy to optimize.
        optimizer: Adam optimizer for the adapted policy parameters.
    """

    def __init__(
        self,
        config: TTVLAConfig,
        policy_adapter: TTVLAPolicyAdapter,
    ):
        """Initialize the TT-RL optimizer.

        Args:
            config: TTVLAConfig containing adaptation hyperparameters including
                adaptation_lr, kl_coefficient, reward_scale, and num_adaptation_steps.
            policy_adapter: TTVLAPolicyAdapter wrapping the policy to be optimized.
                The optimizer will update the adapted action head parameters.
        """
        self.config = config
        self.policy_adapter = policy_adapter

        # Create Adam optimizer for the adapted policy parameters
        self.optimizer = torch.optim.Adam(
            policy_adapter.get_trainable_parameters(),
            lr=config.adaptation_lr,
        )

    def compute_policy_gradient(
        self,
        rewards: torch.Tensor,
        log_probs: torch.Tensor,
    ) -> torch.Tensor:
        """Compute REINFORCE-style policy gradient loss.

        Computes the policy gradient loss as -rewards * log_probs, which
        when minimized, increases the probability of actions that received
        high rewards. The loss is scaled by config.reward_scale.

        Args:
            rewards: Tensor of shape (batch_size,) or (batch_size, horizon)
                containing reward values for each action.
            log_probs: Tensor of same shape as rewards containing log
                probabilities of the taken actions.

        Returns:
            Scalar tensor containing the policy gradient loss.
        """
        # REINFORCE: loss = -reward * log_prob
        # Minimizing this loss maximizes expected reward
        policy_loss = -rewards * log_probs

        # Scale by reward_scale
        policy_loss = self.config.reward_scale * policy_loss

        # Return mean over batch
        return policy_loss.mean()

    def compute_kl_loss(
        self,
        policy_adapter: TTVLAPolicyAdapter,
        backbone_output: Any = None,
        action_input: Any = None,
    ) -> torch.Tensor:
        """Compute KL divergence loss for prior preservation.

        Retrieves the KL divergence between the reference and adapted policies
        from the policy adapter and scales it by config.kl_coefficient.

        Args:
            policy_adapter: TTVLAPolicyAdapter to compute KL divergence from.
            backbone_output: Output from the backbone (required for KL computation).
            action_input: Action head inputs (required for KL computation).

        Returns:
            Scalar tensor containing the scaled KL divergence loss.
        """
        if backbone_output is None or action_input is None:
            # Return zero KL loss if inputs not provided
            return torch.tensor(
                0.0,
                device=policy_adapter.device,
                dtype=policy_adapter.dtype,
            )

        kl_divergence = policy_adapter.compute_kl_divergence(
            backbone_output=backbone_output,
            action_input=action_input,
        )

        # Scale by KL coefficient
        kl_loss = self.config.kl_coefficient * kl_divergence

        return kl_loss

    def step(
        self,
        rewards: torch.Tensor,
        log_probs: torch.Tensor,
        backbone_output: Any = None,
        action_input: Any = None,
    ) -> Dict[str, float]:
        """Perform one optimization step.

        Computes the combined policy gradient and KL divergence loss,
        performs a gradient step on the adapted policy parameters,
        and returns metrics for logging.

        Args:
            rewards: Tensor of shape (batch_size,) or (batch_size, horizon)
                containing reward values.
            log_probs: Tensor of same shape as rewards containing log
                probabilities of actions.
            backbone_output: Optional backbone output for KL computation.
            action_input: Optional action input for KL computation.

        Returns:
            Dictionary containing:
                - 'policy_loss': Policy gradient loss value
                - 'kl_loss': KL divergence loss value
                - 'total_loss': Combined total loss
                - 'mean_reward': Mean reward across batch
        """
        # Zero gradients
        self.optimizer.zero_grad()

        # Compute policy gradient loss
        policy_loss = self.compute_policy_gradient(rewards, log_probs)

        # Compute KL divergence loss for prior preservation
        kl_loss = self.compute_kl_loss(
            self.policy_adapter,
            backbone_output=backbone_output,
            action_input=action_input,
        )

        # Total loss
        total_loss = policy_loss + kl_loss

        # Backward pass
        total_loss.backward()

        # Optimizer step
        self.optimizer.step()

        # Return metrics
        return {
            "policy_loss": policy_loss.item(),
            "kl_loss": kl_loss.item() if isinstance(kl_loss, torch.Tensor) else kl_loss,
            "total_loss": total_loss.item(),
            "mean_reward": rewards.mean().item(),
        }

    def reset(self) -> None:
        """Reset the optimizer state.

        Clears all optimizer state (momentum, etc.) to start fresh.
        This should be called when beginning adaptation for a new episode
        or task.
        """
        # Reset optimizer state by recreating it
        self.optimizer = torch.optim.Adam(
            self.policy_adapter.get_trainable_parameters(),
            lr=self.config.adaptation_lr,
        )
