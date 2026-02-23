# Test-Time VLA Adaptation (TT-VLA)

Test-Time Vision-Language-Action (TT-VLA) adaptation enables on-the-fly policy refinement during inference using reinforcement learning. Based on the approach described in [arXiv:2601.06748](https://arxiv.org/abs/2601.06748), TT-VLA allows GR00T policies to adapt to new environments and tasks without requiring additional training data or offline fine-tuning.

## Overview

### What is TT-VLA?

TT-VLA extends Vision-Language-Action (VLA) models with test-time reinforcement learning capabilities. Unlike traditional fine-tuning which requires collecting new data and retraining offline, TT-VLA adapts the policy during deployment using dense reward signals.

Key features:
- **Online Adaptation**: Improve policy performance in real-time during deployment
- **Dense Reward Learning**: Use step-by-step task progress signals rather than sparse end-of-episode rewards
- **Prior Preservation**: KL divergence constraints prevent catastrophic forgetting of pretrained behavior
- **Modular Design**: Works with existing GR00T policies without architectural changes

### When to Use TT-VLA

TT-VLA is particularly useful when:
- Deploying to environments that differ slightly from training data
- Fine-tuning is impractical due to limited compute or data collection constraints
- Tasks require real-time behavioral adjustment
- You have access to dense reward signals (e.g., distance to goal, task progress estimation)

### Architecture

TT-VLA consists of three main components:

1. **TTVLAPolicyAdapter**: Wraps the GR00T policy and maintains both reference and adapted action heads
2. **TTRLOptimizer**: Performs REINFORCE-style policy gradient updates with KL regularization
3. **AbstractRewardModel**: Interface for computing dense rewards from observations

```
┌─────────────────────────────────────────────────────────────────┐
│                        TTVLAPolicy                               │
│  ┌─────────────────────────────────────────────────────────────┐ │
│  │                   TTVLAPolicyAdapter                        │ │
│  │  ┌─────────────────────┐   ┌──────────────────────────────┐│ │
│  │  │   Gr00tPolicy       │   │    Adapted Action Head       ││ │
│  │  │   (frozen VLM)      │   │    (learnable weights)       ││ │
│  │  └─────────────────────┘   └──────────────────────────────┘│ │
│  └─────────────────────────────────────────────────────────────┘ │
│  ┌─────────────────────────────────────────────────────────────┐ │
│  │                    TTRLOptimizer                             │ │
│  │           Policy Gradient Updates + KL Constraint            │ │
│  └─────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────┘
```

## Quick Start

### Basic Usage

```python
from gr00t.tt_vla import TTVLAPolicy, TTVLAConfig
from gr00t.experiment.data_config import DATA_CONFIG_MAP

# Load data configuration
data_config = DATA_CONFIG_MAP["fourier_gr1_arms_only"]
modality_config = data_config.modality_config()
modality_transform = data_config.transform()

# Create TT-VLA policy
policy = TTVLAPolicy(
    model_path="nvidia/GR00T-N1.5-3B",
    embodiment_tag="gr1",
    modality_config=modality_config,
    modality_transform=modality_transform,
    config=TTVLAConfig(adaptation_enabled=True),
)

# Standard inference (no adaptation)
action = policy.get_action(observations)

# Inference with adaptation
action = policy.get_action_with_adaptation(observations, reward=reward_signal)
```

### With Custom Reward Model

```python
from gr00t.tt_vla import TTVLAPolicy, TTVLAConfig, DistanceReward

# Create distance-based reward model
reward_model = DistanceReward(
    goal_key="goal_position",
    state_key="state.left_arm",
    scale=1.0,
)

# Create policy with reward model
policy = TTVLAPolicy(
    model_path="nvidia/GR00T-N1.5-3B",
    embodiment_tag="gr1",
    modality_config=modality_config,
    modality_transform=modality_transform,
    config=TTVLAConfig(adaptation_enabled=True),
    reward_model=reward_model,
)

# The reward model is automatically called during adaptation
action = policy.get_action_with_adaptation(observations)
```

## API Reference

### TTVLAConfig

Configuration dataclass for TT-VLA test-time adaptation.

```python
@dataclass
class TTVLAConfig:
    adaptation_lr: float = 1e-5        # Learning rate for adaptation
    kl_coefficient: float = 0.1        # Weight for KL divergence constraint
    num_adaptation_steps: int = 1      # Gradient steps per action
    reward_scale: float = 1.0          # Scaling factor for rewards
    adaptation_enabled: bool = True    # Enable/disable adaptation
    freeze_backbone: bool = True       # Freeze VLM backbone (recommended)
```

#### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `adaptation_lr` | float | 1e-5 | Learning rate for policy gradient updates. Lower values provide more stable adaptation. |
| `kl_coefficient` | float | 0.1 | Weight for KL divergence penalty. Higher values preserve more of the pretrained behavior. |
| `num_adaptation_steps` | int | 1 | Number of gradient steps per `get_action_with_adaptation` call. More steps = faster adaptation but higher compute. |
| `reward_scale` | float | 1.0 | Multiplier for reward signals before gradient computation. |
| `adaptation_enabled` | bool | True | Master switch for enabling/disabling adaptation. |
| `freeze_backbone` | bool | True | Whether to freeze the VLM backbone. Should typically be True. |

### TTVLAPolicy

Main user-facing policy class for test-time VLA adaptation.

#### Constructor

```python
TTVLAPolicy(
    model_path: str,
    embodiment_tag: Union[str, EmbodimentTag],
    modality_config: Dict[str, ModalityConfig],
    modality_transform: ComposedModalityTransform,
    config: Optional[TTVLAConfig] = None,
    reward_model: Optional[AbstractRewardModel] = None,
    device: str = "cuda",
    denoising_steps: Optional[int] = None,
)
```

| Parameter | Type | Description |
|-----------|------|-------------|
| `model_path` | str | Path to model checkpoint or HuggingFace hub ID |
| `embodiment_tag` | str or EmbodimentTag | Robot embodiment (e.g., "gr1", "new_embodiment") |
| `modality_config` | Dict | Modality configuration from data config |
| `modality_transform` | ComposedModalityTransform | Data transforms for inference |
| `config` | TTVLAConfig | Adaptation configuration (uses defaults if None) |
| `reward_model` | AbstractRewardModel | Optional reward model for automatic reward computation |
| `device` | str | Device to run on ("cuda" or "cpu") |
| `denoising_steps` | int | Number of denoising steps for action head |

#### Methods

##### `get_action(observations)`

Standard inference without adaptation.

```python
action = policy.get_action(observations)
```

**Args:**
- `observations`: Dictionary of observations (video, state, etc.)

**Returns:**
- Dictionary with `action` key containing predicted actions

##### `get_action_with_adaptation(observations, reward=None, reward_fn=None)`

Inference with optional test-time adaptation.

```python
action = policy.get_action_with_adaptation(
    observations,
    reward=0.5,  # Or provide reward_fn
)
```

**Args:**
- `observations`: Dictionary of observations
- `reward`: Optional scalar reward for previous action
- `reward_fn`: Optional callable `(prev_obs, action, curr_obs) -> float`

**Returns:**
- Dictionary with `action` key

##### `reset_adaptation()`

Reset adapted policy to reference weights.

```python
policy.reset_adaptation()  # Call between episodes
```

Resets:
- Adapted action head weights to reference
- Optimizer state
- Internal observation tracking

##### `adaptation_step(observations, action, reward)`

Manual fine-grained adaptation control.

```python
metrics = policy.adaptation_step(observations, action, reward)
print(metrics)  # {'policy_loss': 0.01, 'kl_loss': 0.002, ...}
```

**Args:**
- `observations`: Current observations
- `action`: Action that was taken
- `reward`: Scalar reward received

**Returns:**
- Dictionary with optimization metrics

##### `adaptation_context(enabled=True)`

Context manager for temporary adaptation control.

```python
# Disable adaptation temporarily
with policy.adaptation_context(enabled=False):
    action = policy.get_action_with_adaptation(obs, reward=r)
    # Adaptation is disabled within this block
# Adaptation state restored outside
```

##### `set_reward_model(reward_model)`

Update the internal reward model.

```python
policy.set_reward_model(new_reward_model)
```

### Reward Models

#### AbstractRewardModel

Base class for reward models. Implement this to create custom reward functions.

```python
from gr00t.tt_vla import AbstractRewardModel

class MyRewardModel(AbstractRewardModel):
    def compute_reward(
        self,
        obs: Dict[str, Any],
        action: Dict[str, Any],
        next_obs: Dict[str, Any],
    ) -> float:
        # Your reward logic here
        return reward_value
```

#### DistanceReward

Reward based on distance to goal states.

```python
from gr00t.tt_vla import DistanceReward

reward_model = DistanceReward(
    goal_key="goal_position",   # Key for goal in observation dict
    state_key="state",          # Key for current position
    scale=1.0,                  # Reward scaling factor
)
```

Computes reward as the distance improvement toward the goal:
- Positive reward when moving closer
- Negative reward when moving away

#### VLMTaskProgressReward

VLM-based task progress estimation (experimental).

```python
from gr00t.tt_vla import VLMTaskProgressReward

reward_model = VLMTaskProgressReward(
    task_description="Pick up the red cube",
    scale=1.0,
)
```

Uses vision-language model features to estimate semantic task progress.

## Configuration Guide

### Hyperparameter Tuning

#### Learning Rate (`adaptation_lr`)

| Value | Use Case |
|-------|----------|
| 1e-6 | Very conservative, slow adaptation |
| **1e-5** | Default, balanced stability/speed |
| 1e-4 | Aggressive, fast adaptation |
| 1e-3 | Very aggressive, may cause instability |

**Tips:**
- Start with default (1e-5) and adjust based on performance
- Lower values if you see erratic behavior
- Higher values if adaptation is too slow

#### KL Coefficient (`kl_coefficient`)

| Value | Effect |
|-------|--------|
| 0.01 | Weak constraint, allows significant deviation |
| **0.1** | Default, moderate preservation |
| 1.0 | Strong constraint, mostly preserves prior |
| 10.0 | Very strong, minimal adaptation |

**Tips:**
- Higher values when pretrained behavior is valuable
- Lower values when environment differs significantly from training

#### Number of Adaptation Steps (`num_adaptation_steps`)

| Value | Trade-off |
|-------|-----------|
| **1** | Default, one gradient step per action |
| 2-5 | Faster adaptation, higher latency |
| 10+ | Very fast adaptation, significant latency |

**Tips:**
- Keep at 1 for real-time applications
- Increase if inference latency is acceptable

### Example Configurations

**Conservative (preserve pretrained behavior):**
```python
config = TTVLAConfig(
    adaptation_lr=1e-6,
    kl_coefficient=1.0,
    num_adaptation_steps=1,
)
```

**Balanced (default):**
```python
config = TTVLAConfig(
    adaptation_lr=1e-5,
    kl_coefficient=0.1,
    num_adaptation_steps=1,
)
```

**Aggressive (fast adaptation):**
```python
config = TTVLAConfig(
    adaptation_lr=1e-4,
    kl_coefficient=0.01,
    num_adaptation_steps=3,
)
```

## Best Practices

### When to Use TT-VLA

**Good candidates:**
- Deployment environment differs slightly from training
- You have access to dense reward signals
- Real-time adaptation is beneficial
- Fine-tuning is impractical

**Not recommended:**
- Environment is identical to training data
- No reward signal available
- Latency is critical (adaptation adds overhead)
- Task requires completely different behavior

### Reward Design Tips

1. **Use Dense Rewards**: Step-by-step signals work better than sparse end-of-episode rewards

2. **Scale Appropriately**: Rewards should be in reasonable range (e.g., -1 to 1)
   ```python
   config = TTVLAConfig(reward_scale=0.1)  # Scale down large rewards
   ```

3. **Consider Shaping**: Distance-based rewards are often more informative than binary success/failure

4. **Validate Offline First**: Test your reward function on logged data before deployment

### Episode Management

Always reset adaptation between episodes:

```python
for episode in range(num_episodes):
    policy.reset_adaptation()  # Start fresh each episode
    
    obs = env.reset()
    done = False
    
    while not done:
        action = policy.get_action_with_adaptation(obs, reward=reward)
        obs, reward, done, info = env.step(action)
```

### Debugging

Monitor adaptation metrics:

```python
for step in range(max_steps):
    metrics = policy.adaptation_step(obs, action, reward)
    
    if step % 10 == 0:
        print(f"Step {step}: loss={metrics['total_loss']:.4f}, "
              f"kl={metrics['kl_loss']:.4f}")
```

Use adaptation context for A/B comparison:

```python
# Compare adapted vs non-adapted behavior
with policy.adaptation_context(enabled=False):
    baseline_action = policy.get_action(obs)

adapted_action = policy.get_action(obs)
```

## Integration Examples

### Simulation Integration

```python
from gr00t.tt_vla import TTVLASimulationClient, TTVLAConfig

# Create simulation client with TT-VLA
client = TTVLASimulationClient(
    model_path="nvidia/GR00T-N1.5-3B",
    config=TTVLAConfig(adaptation_enabled=True),
    # ... other arguments
)

# Run rollout with adaptation
trajectory = client.rollout_with_adaptation(
    task="Pick up the cube",
    max_steps=100,
)
```

### Custom Reward Function

```python
def custom_reward_fn(prev_obs, action, curr_obs):
    """Example: reward based on gripper state change."""
    gripper_prev = prev_obs.get("state.gripper", 0)
    gripper_curr = curr_obs.get("state.gripper", 0)
    
    # Reward for gripper closing (grasping)
    if gripper_curr > gripper_prev:
        return 0.5
    return 0.0

# Use with policy
action = policy.get_action_with_adaptation(
    observations,
    reward_fn=custom_reward_fn,
)
```

## Troubleshooting

| Issue | Possible Cause | Solution |
|-------|---------------|----------|
| No adaptation effect | `adaptation_enabled=False` | Check config setting |
| Erratic behavior | Learning rate too high | Reduce `adaptation_lr` |
| Slow adaptation | Learning rate too low | Increase `adaptation_lr` |
| Forgetting pretrained behavior | KL coefficient too low | Increase `kl_coefficient` |
| High latency | Too many adaptation steps | Reduce `num_adaptation_steps` |

## Further Reading

- [TT-VLA Tutorial Notebook](./5_1_tt_vla_tutorial.ipynb)
- [GR00T Inference Tutorial](./1_gr00t_inference.ipynb)
- [arXiv:2601.06748 - Test-Time Reinforcement Learning](https://arxiv.org/abs/2601.06748)
