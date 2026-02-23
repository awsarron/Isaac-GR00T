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

"""
TT-VLA Policy Evaluation Script

This script evaluates TT-VLA policies on recorded datasets with optional
test-time adaptation. It supports tracking adaptation metrics like KL divergence.

Example usage:
    python scripts/tt_vla_eval.py --model-path nvidia/GR00T-N1.5-3B --plot

With adaptation enabled:
    python scripts/tt_vla_eval.py --model-path nvidia/GR00T-N1.5-3B \
        --enable-adaptation --kl-coefficient 0.1

"""

import warnings
from dataclasses import dataclass, field
from typing import List, Literal

import numpy as np
import tyro

from gr00t.data.dataset import LeRobotSingleDataset
from gr00t.data.embodiment_tags import EMBODIMENT_TAG_MAPPING
from gr00t.eval.robot import RobotInferenceClient
from gr00t.experiment.data_config import load_data_config
from gr00t.model.policy import BasePolicy
from gr00t.tt_vla import TTVLAConfig, TTVLAPolicy
from gr00t.utils.eval import calc_mse_for_single_trajectory

warnings.simplefilter("ignore", category=FutureWarning)


@dataclass
class ArgsConfig:
    """Configuration for evaluating a TT-VLA policy."""

    host: str = "localhost"
    """Host to connect to."""

    port: int = 5555
    """Port to connect to."""

    plot: bool = False
    """Whether to plot the images."""

    modality_keys: List[str] = field(default_factory=lambda: ["right_arm", "left_arm"])
    """Modality keys to evaluate."""

    data_config: str = "fourier_gr1_arms_only"
    """
    Data config to use, e.g. so100, fourier_gr1_arms_only, unitree_g1, etc.
    Or a path to a custom data config file. e.g. "module:ClassName" format.
    See gr00t/experiment/data_config.py for more details.
    """

    steps: int = 150
    """Number of steps to evaluate."""

    trajs: int = 1
    """Number of trajectories to evaluate."""

    start_traj: int = 0
    """Start trajectory to evaluate."""

    action_horizon: int = None
    """Action horizon to evaluate. If None, will use the data config's action horizon."""

    video_backend: Literal["decord", "torchvision_av"] = "decord"
    """Video backend to use for various codec options. h264: decord or av: torchvision_av"""

    dataset_path: str = "demo_data/robot_sim.PickNPlace/"
    """Path to the dataset."""

    embodiment_tag: Literal[tuple(EMBODIMENT_TAG_MAPPING.keys())] = "gr1"
    """Embodiment tag to use."""

    model_path: str = None
    """Path to the model checkpoint."""

    denoising_steps: int = 4
    """Number of denoising steps to use."""

    save_plot_path: str = None
    """Path to save the plot."""

    plot_state: bool = False
    """Whether to plot the state."""

    # TT-VLA specific arguments
    enable_adaptation: bool = False
    """Whether to enable test-time adaptation during evaluation."""

    kl_coefficient: float = 0.1
    """KL divergence coefficient for adaptation."""

    adaptation_lr: float = 1e-5
    """Learning rate for adaptation optimizer."""

    num_adaptation_steps: int = 1
    """Number of adaptation steps per reward signal."""

    log_adaptation_metrics: bool = True
    """Whether to log adaptation metrics (KL divergence, etc.)."""


def main(args: ArgsConfig):
    data_config = load_data_config(args.data_config)

    # Set action_horizon from data config if not provided
    if args.action_horizon is None:
        args.action_horizon = len(data_config.action_indices)
        print(f"Using action_horizon={args.action_horizon} from data config '{args.data_config}'")

    if args.model_path is not None:
        import torch

        modality_config = data_config.modality_config()
        modality_transform = data_config.transform()

        # Create TT-VLA config with specified parameters
        tt_vla_config = TTVLAConfig(
            adaptation_enabled=args.enable_adaptation,
            kl_coefficient=args.kl_coefficient,
            learning_rate=args.adaptation_lr,
            num_adaptation_steps=args.num_adaptation_steps,
        )

        print(f"Creating TT-VLA policy with adaptation_enabled={args.enable_adaptation}")
        if args.enable_adaptation:
            print(f"  KL coefficient: {args.kl_coefficient}")
            print(f"  Adaptation LR: {args.adaptation_lr}")
            print(f"  Num adaptation steps: {args.num_adaptation_steps}")

        policy: BasePolicy = TTVLAPolicy(
            model_path=args.model_path,
            modality_config=modality_config,
            modality_transform=modality_transform,
            embodiment_tag=args.embodiment_tag,
            denoising_steps=args.denoising_steps,
            device="cuda" if torch.cuda.is_available() else "cpu",
            config=tt_vla_config,
        )
    else:
        # Use remote inference client if no model path provided
        policy: BasePolicy = RobotInferenceClient(host=args.host, port=args.port)

    # Get the supported modalities for the policy
    modality = policy.get_modality_config()
    print("Current modality config: \n", modality)

    # Create the dataset
    dataset = LeRobotSingleDataset(
        dataset_path=args.dataset_path,
        modality_configs=modality,
        video_backend=args.video_backend,
        video_backend_kwargs=None,
        transforms=None,  # We'll handle transforms separately through the policy
        embodiment_tag=args.embodiment_tag,
    )

    print(len(dataset))
    # Make a prediction
    obs = dataset[0]
    for k, v in obs.items():
        if isinstance(v, np.ndarray):
            print(k, v.shape)
        else:
            print(k, v)

    for k, v in dataset.get_step_data(0, 0).items():
        if isinstance(v, np.ndarray):
            print(k, v.shape)
        else:
            print(k, v)

    print("Total trajectories:", len(dataset.trajectory_lengths))
    print("All trajectories:", dataset.trajectory_lengths)
    print("Running on all trajs with modality keys:", args.modality_keys)

    all_mse = []
    adaptation_metrics = []

    for traj_id in range(args.start_traj, args.start_traj + args.trajs):
        print("Running trajectory:", traj_id)

        # Reset adaptation state at the start of each trajectory
        if (
            args.enable_adaptation
            and args.model_path is not None
            and hasattr(policy, "reset_adaptation")
        ):
            policy.reset_adaptation()
            print("  Reset adaptation state for new trajectory")

        mse = calc_mse_for_single_trajectory(
            policy,
            dataset,
            traj_id,
            modality_keys=args.modality_keys,
            steps=args.steps,
            action_horizon=args.action_horizon,
            plot=args.plot,
            plot_state=args.plot_state,
            save_plot_path=args.save_plot_path,
        )
        print("MSE:", mse)
        all_mse.append(mse)

        # Log adaptation metrics if enabled
        if args.log_adaptation_metrics and args.enable_adaptation and args.model_path is not None:
            if hasattr(policy, "optimizer") and hasattr(policy.optimizer, "get_metrics"):
                metrics = policy.optimizer.get_metrics()
                adaptation_metrics.append(metrics)
                print(f"  Adaptation metrics: {metrics}")

    print("Average MSE across all trajs:", np.mean(all_mse))

    # Print summary of adaptation metrics
    if adaptation_metrics:
        print("\n=== Adaptation Metrics Summary ===")
        for i, metrics in enumerate(adaptation_metrics):
            print(f"Trajectory {args.start_traj + i}: {metrics}")

    print("Done")
    exit()


if __name__ == "__main__":
    # Parse arguments using tyro
    config = tyro.cli(ArgsConfig)
    main(config)
