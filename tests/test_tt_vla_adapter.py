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

"""Unit tests for TT-VLA policy adapter (mock-based, no GPU needed)."""

from unittest.mock import MagicMock

import pytest
import torch
import torch.nn as nn

from gr00t.tt_vla.config import TTVLAConfig
from gr00t.tt_vla.policy_adapter import TTVLAPolicyAdapter


class MockActionHead(nn.Module):
    """Mock action head for testing adapter without GPU."""

    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(10, 10)
        self.action_horizon = 16
        self.action_dim = 10
        self._device = torch.device("cpu")
        self._dtype = torch.float32

    @property
    def device(self):
        return self._device

    @property
    def dtype(self):
        return self._dtype

    def parameters(self):
        return self.linear.parameters()

    def state_dict(self):
        return {"linear.weight": self.linear.weight, "linear.bias": self.linear.bias}

    def load_state_dict(self, state_dict):
        self.linear.weight.data.copy_(state_dict["linear.weight"])
        self.linear.bias.data.copy_(state_dict["linear.bias"])


@pytest.fixture
def mock_policy():
    """Create a mock Gr00tPolicy with minimal structure needed for adapter."""
    policy = MagicMock()
    policy.model = MagicMock()
    policy.model.action_head = MockActionHead()
    policy.get_action = MagicMock(return_value={"action": torch.zeros(16, 10).numpy()})
    return policy


@pytest.fixture
def config():
    """Create default TTVLAConfig for tests."""
    return TTVLAConfig()


class TestTTVLAPolicyAdapter:
    """Tests for TTVLAPolicyAdapter class."""

    def test_adapter_wraps_policy(self, mock_policy, config):
        """Verify adapter wraps policy and creates reference/adapted heads."""
        adapter = TTVLAPolicyAdapter(policy=mock_policy, config=config)

        # Check adapter stores policy and config
        assert adapter.policy is mock_policy
        assert adapter.config is config

        # Check reference and adapted action heads exist
        assert adapter.reference_action_head is not None
        assert adapter.adapted_action_head is not None

        # Check they are different objects
        assert adapter.reference_action_head is not adapter.adapted_action_head

    def test_adapter_freezes_reference_head(self, mock_policy, config):
        """Verify reference action head is frozen (no gradients)."""
        adapter = TTVLAPolicyAdapter(policy=mock_policy, config=config)

        # Reference head should have requires_grad=False
        for param in adapter.reference_action_head.parameters():
            assert param.requires_grad is False

    def test_adapter_adapted_head_is_trainable(self, mock_policy, config):
        """Verify adapted action head is trainable (gradients enabled)."""
        adapter = TTVLAPolicyAdapter(policy=mock_policy, config=config)

        # Adapted head should have requires_grad=True
        for param in adapter.adapted_action_head.parameters():
            assert param.requires_grad is True

    def test_get_trainable_parameters(self, mock_policy, config):
        """Verify get_trainable_parameters returns iterable of parameters."""
        adapter = TTVLAPolicyAdapter(policy=mock_policy, config=config)

        params = list(adapter.get_trainable_parameters())

        # Should return parameters
        assert len(params) > 0

        # All returned parameters should have requires_grad=True
        for param in params:
            assert param.requires_grad is True
            assert isinstance(param, torch.nn.Parameter)

    def test_get_action_delegates_to_policy(self, mock_policy, config):
        """Verify get_action calls underlying policy's get_action."""
        adapter = TTVLAPolicyAdapter(policy=mock_policy, config=config)

        observations = {"video.ego_view": torch.zeros(1, 256, 256, 3)}
        result = adapter.get_action(observations)

        # Policy's get_action should have been called
        mock_policy.get_action.assert_called_once_with(observations)
        assert "action" in result

    def test_reset_adaptation_restores_weights(self, mock_policy, config):
        """Verify reset_adaptation restores adapted head to reference state."""
        adapter = TTVLAPolicyAdapter(policy=mock_policy, config=config)

        # Modify adapted head weights
        with torch.no_grad():
            for param in adapter.adapted_action_head.parameters():
                param.add_(1.0)

        # Verify weights are different
        for ref_param, adapted_param in zip(
            adapter.reference_action_head.parameters(),
            adapter.adapted_action_head.parameters(),
        ):
            assert not torch.allclose(ref_param, adapted_param)

        # Reset adaptation
        adapter.reset_adaptation()

        # Verify weights match again
        for ref_param, adapted_param in zip(
            adapter.reference_action_head.parameters(),
            adapter.adapted_action_head.parameters(),
        ):
            assert torch.allclose(ref_param, adapted_param)

    def test_reset_adaptation_re_enables_gradients(self, mock_policy, config):
        """Verify reset_adaptation keeps adapted head trainable."""
        adapter = TTVLAPolicyAdapter(policy=mock_policy, config=config)

        # Disable gradients manually
        for param in adapter.adapted_action_head.parameters():
            param.requires_grad = False

        adapter.reset_adaptation()

        # Gradients should be re-enabled
        for param in adapter.adapted_action_head.parameters():
            assert param.requires_grad is True

    def test_restore_original_policy(self, mock_policy, config):
        """Verify restore_original_policy restores original action head."""
        original_action_head = mock_policy.model.action_head

        adapter = TTVLAPolicyAdapter(policy=mock_policy, config=config)

        # Policy's action head should be replaced with adapted head
        assert mock_policy.model.action_head is adapter.adapted_action_head

        # Restore original
        adapter.restore_original_policy()

        # Should be back to original
        assert mock_policy.model.action_head is original_action_head

    def test_device_property(self, mock_policy, config):
        """Verify device property returns adapted head's device."""
        adapter = TTVLAPolicyAdapter(policy=mock_policy, config=config)

        assert adapter.device == torch.device("cpu")

    def test_dtype_property(self, mock_policy, config):
        """Verify dtype property returns adapted head's dtype."""
        adapter = TTVLAPolicyAdapter(policy=mock_policy, config=config)

        assert adapter.dtype == torch.float32

    def test_adapter_replaces_policy_action_head(self, mock_policy, config):
        """Verify adapter replaces policy's action head with adapted head."""
        original_head = mock_policy.model.action_head

        adapter = TTVLAPolicyAdapter(policy=mock_policy, config=config)

        # Policy's action head should now be the adapted head
        assert mock_policy.model.action_head is adapter.adapted_action_head
        assert mock_policy.model.action_head is not original_head

        # Original should be stored
        assert adapter._original_action_head is original_head
