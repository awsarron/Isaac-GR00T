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

"""Policy adapter for TT-VLA test-time adaptation.

This module provides the TTVLAPolicyAdapter class that wraps a Gr00tPolicy
for test-time adaptation. It maintains both a frozen reference action head
and a trainable adapted action head to enable policy gradient updates while
preserving the ability to measure drift from the original policy.
"""

import copy
from typing import Any, Dict, Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F

from gr00t.model.policy import Gr00tPolicy
from gr00t.tt_vla.config import TTVLAConfig


class TTVLAPolicyAdapter:
    """Adapter that wraps Gr00tPolicy for test-time adaptation.

    This adapter maintains:
    - A reference action head (frozen copy of original) for prior preservation
    - An adapted action head (trainable copy) for gradient-based updates

    The adapter enables computing KL divergence between the reference and
    adapted policies to constrain adaptation and preserve pretrained behavior.

    Attributes:
        policy: The wrapped Gr00tPolicy instance.
        config: TTVLAConfig with adaptation hyperparameters.
        reference_action_head: Frozen copy of the original action head.
        adapted_action_head: Trainable copy for adaptation.
    """

    def __init__(
        self,
        policy: Gr00tPolicy,
        config: TTVLAConfig,
    ):
        """Initialize the TT-VLA policy adapter.

        Args:
            policy: The Gr00tPolicy to wrap for adaptation.
            config: TTVLAConfig containing adaptation hyperparameters.
        """
        self.policy = policy
        self.config = config

        # Get the original action head from the policy's model
        original_action_head = policy.model.action_head

        # Create reference (frozen) copy of action head
        self.reference_action_head = copy.deepcopy(original_action_head)
        self.reference_action_head.eval()
        for param in self.reference_action_head.parameters():
            param.requires_grad = False

        # Create adapted (trainable) copy of action head
        self.adapted_action_head = copy.deepcopy(original_action_head)
        self.adapted_action_head.train()
        for param in self.adapted_action_head.parameters():
            param.requires_grad = True

        # Replace the policy's action head with the adapted one
        self._original_action_head = policy.model.action_head
        policy.model.action_head = self.adapted_action_head

    def get_action(self, observations: Dict[str, Any]) -> Dict[str, Any]:
        """Get action from the adapted policy.

        This method uses the adapted action head (which may have been updated
        via gradient-based adaptation) to compute actions.

        Args:
            observations: Dictionary of observations from the environment.
                Expected keys depend on the policy's modality config, typically
                including 'video.<camera>', 'state.<embodiment>', etc.

        Returns:
            Dictionary containing the predicted action, typically with key
            'action' containing a numpy array of shape (action_horizon, action_dim).
        """
        # The policy already uses self.adapted_action_head since we replaced it
        return self.policy.get_action(observations)

    def compute_kl_divergence(
        self,
        backbone_output: Any,
        action_input: Any,
        num_samples: int = 100,
    ) -> torch.Tensor:
        """Compute KL divergence between reference and adapted action heads.

        Since the flow matching action head uses a denoising process rather than
        an explicit distribution, we estimate KL divergence by comparing the
        predicted velocities (outputs) between reference and adapted heads at
        multiple timesteps during the denoising process.

        Args:
            backbone_output: Output from the backbone (vision-language features).
            action_input: Action head inputs including state and embodiment info.
            num_samples: Number of noise samples to use for estimation.

        Returns:
            Scalar tensor containing estimated KL divergence.
        """
        device = self.adapted_action_head.device
        dtype = self.adapted_action_head.dtype

        # Get batch size from backbone output
        vl_embs = backbone_output.backbone_features
        batch_size = vl_embs.shape[0]

        # Sample random noise trajectories for comparison
        action_horizon = self.adapted_action_head.action_horizon
        action_dim = self.adapted_action_head.action_dim

        total_kl = torch.tensor(0.0, device=device, dtype=dtype)

        # Process backbone output through both heads
        ref_backbone_output = self.reference_action_head.process_backbone_output(
            copy.copy(backbone_output)
        )
        adapted_backbone_output = self.adapted_action_head.process_backbone_output(
            copy.copy(backbone_output)
        )

        for _ in range(num_samples):
            # Sample random actions (noisy trajectories)
            noisy_actions = torch.randn(
                size=(batch_size, action_horizon, action_dim),
                dtype=dtype,
                device=device,
            )

            # Sample random timestep
            t = torch.rand(batch_size, device=device, dtype=dtype)
            t_discretized = (t * self.reference_action_head.num_timestep_buckets).long()

            embodiment_id = action_input.embodiment_id

            # Get state embeddings from both heads
            ref_state_features = self.reference_action_head.state_encoder(
                action_input.state, embodiment_id
            )
            adapted_state_features = self.adapted_action_head.state_encoder(
                action_input.state, embodiment_id
            )

            # Encode noisy actions through both heads
            ref_action_features = self.reference_action_head.action_encoder(
                noisy_actions, t_discretized, embodiment_id
            )
            adapted_action_features = self.adapted_action_head.action_encoder(
                noisy_actions, t_discretized, embodiment_id
            )

            # Add position embeddings if configured
            if self.reference_action_head.config.add_pos_embed:
                pos_ids = torch.arange(
                    ref_action_features.shape[1], dtype=torch.long, device=device
                )
                ref_pos_embs = self.reference_action_head.position_embedding(pos_ids).unsqueeze(0)
                adapted_pos_embs = self.adapted_action_head.position_embedding(pos_ids).unsqueeze(0)
                ref_action_features = ref_action_features + ref_pos_embs
                adapted_action_features = adapted_action_features + adapted_pos_embs

            # Build full sequences
            ref_future_tokens = self.reference_action_head.future_tokens.weight.unsqueeze(0).expand(
                batch_size, -1, -1
            )
            adapted_future_tokens = self.adapted_action_head.future_tokens.weight.unsqueeze(
                0
            ).expand(batch_size, -1, -1)

            ref_sa_embs = torch.cat(
                (ref_state_features, ref_future_tokens, ref_action_features), dim=1
            )
            adapted_sa_embs = torch.cat(
                (adapted_state_features, adapted_future_tokens, adapted_action_features),
                dim=1,
            )

            # Run through DiT models
            ref_vl_embs = ref_backbone_output.backbone_features
            adapted_vl_embs = adapted_backbone_output.backbone_features

            with torch.no_grad():
                ref_output = self.reference_action_head.model(
                    hidden_states=ref_sa_embs,
                    encoder_hidden_states=ref_vl_embs,
                    timestep=t_discretized,
                )
            adapted_output = self.adapted_action_head.model(
                hidden_states=adapted_sa_embs,
                encoder_hidden_states=adapted_vl_embs,
                timestep=t_discretized,
            )

            # Decode to velocity predictions
            with torch.no_grad():
                ref_pred = self.reference_action_head.action_decoder(ref_output, embodiment_id)
            adapted_pred = self.adapted_action_head.action_decoder(adapted_output, embodiment_id)

            # Extract action portion
            ref_velocity = ref_pred[:, -action_horizon:]
            adapted_velocity = adapted_pred[:, -action_horizon:]

            # Compute MSE as KL proxy (for Gaussian-like outputs)
            # Higher MSE = larger distribution divergence
            kl_sample = F.mse_loss(adapted_velocity, ref_velocity, reduction="mean")
            total_kl = total_kl + kl_sample

        return total_kl / num_samples

    def get_trainable_parameters(self) -> Iterator[nn.Parameter]:
        """Get iterator over trainable parameters of the adapted action head.

        Returns:
            Iterator yielding all parameters of the adapted action head
            that have requires_grad=True.
        """
        for param in self.adapted_action_head.parameters():
            if param.requires_grad:
                yield param

    def reset_adaptation(self) -> None:
        """Reset the adapted action head to match the reference.

        This restores the adapted policy to its original state,
        discarding any adaptation that has occurred.
        """
        # Copy weights from reference back to adapted
        self.adapted_action_head.load_state_dict(self.reference_action_head.state_dict())
        self.adapted_action_head.train()
        for param in self.adapted_action_head.parameters():
            param.requires_grad = True

    def restore_original_policy(self) -> None:
        """Restore the original policy's action head.

        This should be called when done with adaptation to return
        the wrapped policy to its original state.
        """
        self.policy.model.action_head = self._original_action_head

    @property
    def device(self) -> torch.device:
        """Get the device of the adapted action head."""
        return self.adapted_action_head.device

    @property
    def dtype(self) -> torch.dtype:
        """Get the dtype of the adapted action head."""
        return self.adapted_action_head.dtype
