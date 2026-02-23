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

"""Unit tests for TT-VLA reward models."""

import numpy as np
import pytest

from gr00t.tt_vla.reward import (
    AbstractRewardModel,
    DistanceReward,
    VLMTaskProgressReward,
)


class TestAbstractRewardModel:
    """Tests for AbstractRewardModel base class."""

    def test_abstract_reward_model_interface(self):
        """Verify AbstractRewardModel cannot be instantiated directly."""
        with pytest.raises(TypeError, match="Can't instantiate abstract class"):
            AbstractRewardModel()

    def test_abstract_reward_model_requires_compute_reward(self):
        """Verify subclass must implement compute_reward method."""

        class IncompleteReward(AbstractRewardModel):
            pass

        with pytest.raises(TypeError, match="Can't instantiate abstract class"):
            IncompleteReward()


class TestDistanceReward:
    """Tests for DistanceReward model."""

    def test_distance_reward_init_defaults(self):
        """Test DistanceReward initializes with default values."""
        reward_model = DistanceReward()

        assert reward_model.goal_key == "goal_position"
        assert reward_model.state_key == "state"
        assert reward_model.scale == 1.0

    def test_distance_reward_init_custom(self):
        """Test DistanceReward initializes with custom values."""
        reward_model = DistanceReward(
            goal_key="target",
            state_key="position",
            scale=2.5,
        )

        assert reward_model.goal_key == "target"
        assert reward_model.state_key == "position"
        assert reward_model.scale == 2.5

    def test_distance_reward_compute_positive(self):
        """Test compute_reward returns positive reward when moving closer to goal."""
        reward_model = DistanceReward()

        obs = {
            "goal_position": np.array([1.0, 0.0, 0.0]),
            "state": np.array([0.0, 0.0, 0.0]),  # Distance = 1.0
        }
        action = {}
        next_obs = {
            "state": np.array([0.5, 0.0, 0.0]),  # Distance = 0.5
        }

        reward = reward_model.compute_reward(obs, action, next_obs)

        assert isinstance(reward, float)
        assert reward > 0  # Positive because we moved closer
        assert np.isclose(reward, 0.5)  # 1.0 - 0.5 = 0.5 improvement

    def test_distance_reward_compute_negative(self):
        """Test compute_reward returns negative reward when moving away from goal."""
        reward_model = DistanceReward()

        obs = {
            "goal_position": np.array([1.0, 0.0, 0.0]),
            "state": np.array([0.5, 0.0, 0.0]),  # Distance = 0.5
        }
        action = {}
        next_obs = {
            "state": np.array([0.0, 0.0, 0.0]),  # Distance = 1.0
        }

        reward = reward_model.compute_reward(obs, action, next_obs)

        assert isinstance(reward, float)
        assert reward < 0  # Negative because we moved away
        assert np.isclose(reward, -0.5)  # 0.5 - 1.0 = -0.5 improvement

    def test_distance_reward_compute_with_scale(self):
        """Test compute_reward applies scale factor correctly."""
        reward_model = DistanceReward(scale=2.0)

        obs = {
            "goal_position": np.array([1.0, 0.0, 0.0]),
            "state": np.array([0.0, 0.0, 0.0]),
        }
        action = {}
        next_obs = {
            "state": np.array([0.5, 0.0, 0.0]),
        }

        reward = reward_model.compute_reward(obs, action, next_obs)

        assert isinstance(reward, float)
        assert np.isclose(reward, 1.0)  # 0.5 improvement * 2.0 scale = 1.0

    def test_distance_reward_compute_missing_keys(self):
        """Test compute_reward handles missing keys gracefully with zeros."""
        reward_model = DistanceReward()

        obs = {}  # No goal_position or state
        action = {}
        next_obs = {}

        # Should not raise, returns 0 since default positions are zeros
        reward = reward_model.compute_reward(obs, action, next_obs)

        assert isinstance(reward, float)
        assert reward == 0.0


class TestVLMTaskProgressReward:
    """Tests for VLMTaskProgressReward model."""

    def test_vlm_task_progress_init_defaults(self):
        """Test VLMTaskProgressReward initializes with default values."""
        reward_model = VLMTaskProgressReward()

        assert reward_model.task_description is None
        assert reward_model.scale == 1.0
        assert reward_model._vlm_backbone is None

    def test_vlm_task_progress_init_custom(self):
        """Test VLMTaskProgressReward initializes with custom values."""
        reward_model = VLMTaskProgressReward(
            task_description="Pick up the red cube",
            scale=1.5,
        )

        assert reward_model.task_description == "Pick up the red cube"
        assert reward_model.scale == 1.5

    def test_vlm_task_progress_placeholder_returns_zero(self):
        """Test compute_reward returns 0.0 when VLM backbone is not set."""
        reward_model = VLMTaskProgressReward(task_description="Test task")

        obs = {"video.ego_view": np.zeros((256, 256, 3))}
        action = {}
        next_obs = {"video.ego_view": np.zeros((256, 256, 3))}

        reward = reward_model.compute_reward(obs, action, next_obs)

        assert isinstance(reward, float)
        assert reward == 0.0

    def test_vlm_task_progress_set_vlm_backbone(self):
        """Test set_vlm_backbone stores the backbone."""
        reward_model = VLMTaskProgressReward()

        # Mock backbone (any object works for this test)
        mock_backbone = object()
        reward_model.set_vlm_backbone(mock_backbone)

        assert reward_model._vlm_backbone is mock_backbone

    def test_vlm_task_progress_with_backbone_returns_zero(self):
        """Test compute_reward returns 0.0 even with backbone (placeholder impl)."""
        reward_model = VLMTaskProgressReward()
        reward_model.set_vlm_backbone(object())

        obs = {"video.ego_view": np.zeros((256, 256, 3))}
        action = {}
        next_obs = {"video.ego_view": np.zeros((256, 256, 3))}

        # Current placeholder returns 0.0 even with backbone
        reward = reward_model.compute_reward(obs, action, next_obs)

        assert isinstance(reward, float)
        assert reward == 0.0
