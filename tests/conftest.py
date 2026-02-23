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

"""Shared pytest fixtures for TT-VLA unit tests."""

import pytest
import numpy as np


@pytest.fixture
def mock_tt_vla_config():
    """Create a TTVLAConfig with default values for testing."""
    from gr00t.tt_vla.config import TTVLAConfig

    return TTVLAConfig()


@pytest.fixture
def mock_observation():
    """Create mock observation data for testing."""
    return {"video.ego_view": np.random.randint(0, 256, (1, 256, 256, 3), dtype=np.uint8)}
