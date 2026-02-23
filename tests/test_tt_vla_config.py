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

"""Unit tests for TT-VLA configuration module."""

# Import directly from config module to avoid import chain
from gr00t.tt_vla.config import TTVLAConfig


class TestTTVLAConfig:
    """Tests for TTVLAConfig dataclass."""

    def test_config_defaults(self):
        """Test that TTVLAConfig has correct default values."""
        config = TTVLAConfig()

        assert config.adaptation_lr == 1e-5
        assert config.kl_coefficient == 0.1
        assert config.num_adaptation_steps == 1
        assert config.reward_scale == 1.0
        assert config.adaptation_enabled is True
        assert config.freeze_backbone is True

    def test_config_custom_values(self):
        """Test that TTVLAConfig accepts and stores custom values."""
        config = TTVLAConfig(
            adaptation_lr=1e-4,
            kl_coefficient=0.5,
            num_adaptation_steps=3,
            reward_scale=2.0,
            adaptation_enabled=False,
            freeze_backbone=False,
        )

        assert config.adaptation_lr == 1e-4
        assert config.kl_coefficient == 0.5
        assert config.num_adaptation_steps == 3
        assert config.reward_scale == 2.0
        assert config.adaptation_enabled is False
        assert config.freeze_backbone is False

    def test_config_partial_override(self):
        """Test that TTVLAConfig can partially override defaults."""
        config = TTVLAConfig(adaptation_lr=5e-6, kl_coefficient=0.2)

        # Overridden values
        assert config.adaptation_lr == 5e-6
        assert config.kl_coefficient == 0.2

        # Default values still applied
        assert config.num_adaptation_steps == 1
        assert config.reward_scale == 1.0
        assert config.adaptation_enabled is True
        assert config.freeze_backbone is True
