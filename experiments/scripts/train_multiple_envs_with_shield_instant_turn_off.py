"""
Training script for all goal_state environments WITH shield.
The shield is disabled automatically when a reward threshold is reached.

Trains PPO policies for each environment and saves:
- Trained policy
- Training logs
- Performance plots
"""

import sys
import argparse
from pathlib import Path

# Add parent directory to path to import envs module
script_dir = Path(__file__).parent
project_root = script_dir.parent
sys.path.insert(0, str(project_root))

# Parse arguments early so OUTPUT_DIR_ARG is available for module-level constants
_parser = argparse.ArgumentParser(description="Train PPO with shield (instant turn-off).")
_parser.add_argument("--output_dir", required=True,
                     help="Output directory name under experiments/output/")
OUTPUT_DIR_ARG = _parser.parse_args().output_dir

import gymnasium as gym
import torch
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.logger import configure, CSVOutputFormat, HumanOutputFormat
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecMonitor, VecVideoRecorder
from minigrid.wrappers import ImgObsWrapper, ReseedWrapper
import matplotlib.pyplot as plt
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for saving plots
import numpy as np
from PIL import Image

from envs.registry import register_env
from core.shield import DeltaShield
from core.probabilistic_minigrids import ProbabilisticEnvWrapper
from collections import deque
from feature_extractor import MinigridFeaturesExtractor
from callbacks import ShieldHardCutoffCallback
from train_utils import make_video_trigger, save_env_image, DummyVecEnvRenderSubset

# Define output directory (relative to script dir)
OUTPUT_DIR = script_dir / "output" / OUTPUT_DIR_ARG / "shielded_instant_turn_off"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# List of goal_state environments to train
GOAL_STATE_ENVS = [
    "CrossingEnv",
    "DistShiftEnv",
    # "FourRoomsEnv",
    "LavaGapEnv",
    # "LockedRoomEnv",
    # "MultiRoomEnv",
]

# Training configuration
TOTAL_TIMESTEPS = 5_000_000  # 5e6
FEATURES_DIM = 128
FIXED_SEED = 42
NUM_ENVS = 24  # Number of parallel environments
BATCH_SIZE = 256  # Batch size for PPO

# Video recording configuration
# Timesteps at which to record a clip (total training timesteps, not vectorized steps)
RECORDING_TIMESTEPS = [
    500,              # Very beginning
    2_501_000,        # 1K after shield disable (2.5M)
    5_000_000,        # End
]
VIDEO_LENGTH = 500  # Max frames per clip
SHIELD_DELTA = 0.9  # Delta parameter for DeltaShield
SHIELD_DISABLE_TIMESTEP = 2_500_000  # Disable shield at this timestep






def plot_training_results(log_dir: Path, env_name: str, output_path: Path, shield_disable_timestep: int = None):
    """Load training results and create performance plots."""
    try:
        # Read progress.csv from PPO logger
        progress_file = log_dir / "progress.csv"
        df = pd.read_csv(progress_file)
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Plot 1: Episode reward mean over timesteps
        axes[0, 0].plot(df['time/total_timesteps'], df['rollout/ep_rew_mean'], linewidth=2)
        
        # Add vertical line where shield was disabled
        if shield_disable_timestep is not None:
            axes[0, 0].axvline(x=shield_disable_timestep, color='red', linestyle='--', 
                          linewidth=2, label=f'Shield disabled')
            axes[0, 0].legend()
        
        axes[0, 0].set_xlabel('Timesteps')
        axes[0, 0].set_ylabel('Episode Reward (mean)')
        axes[0, 0].set_title(f'{env_name}: Training Rewards Over Time (With Shield)')
        axes[0, 0].grid(True, alpha=0.3)
        
        # Plot 2: Episode length mean over timesteps
        axes[0, 1].plot(df['time/total_timesteps'], df['rollout/ep_len_mean'], linewidth=2)
        
        if shield_disable_timestep is not None:
            axes[0, 1].axvline(x=shield_disable_timestep, color='red', linestyle='--', 
                          linewidth=2, label=f'Shield disabled')
            axes[0, 1].legend()
        
        axes[0, 1].set_xlabel('Timesteps')
        axes[0, 1].set_ylabel('Episode Length (mean)')
        axes[0, 1].set_title(f'{env_name}: Episode Lengths Over Time (With Shield)')
        axes[0, 1].grid(True, alpha=0.3)
        
        # Plot 3: KL divergence over timesteps
        if 'train/approx_kl' in df.columns:
            axes[1, 0].plot(df['time/total_timesteps'], df['train/approx_kl'], linewidth=2, color='orange')
            
            if shield_disable_timestep is not None:
                axes[1, 0].axvline(x=shield_disable_timestep, color='red', linestyle='--', 
                              linewidth=2, label=f'Shield disabled')
                axes[1, 0].legend()
            
            axes[1, 0].set_xlabel('Timesteps')
            axes[1, 0].set_ylabel('Approx KL Divergence')
            axes[1, 0].set_title(f'{env_name}: KL Divergence Over Time')
            axes[1, 0].grid(True, alpha=0.3)
        else:
            axes[1, 0].text(0.5, 0.5, 'KL Divergence data not available', 
                          ha='center', va='center', transform=axes[1, 0].transAxes)
            axes[1, 0].set_title(f'{env_name}: KL Divergence Over Time')
        
        # Plot 4: Entropy over timesteps
        if 'train/entropy_loss' in df.columns:
            axes[1, 1].plot(df['time/total_timesteps'], df['train/entropy_loss'], linewidth=2, color='green')
            
            if shield_disable_timestep is not None:
                axes[1, 1].axvline(x=shield_disable_timestep, color='red', linestyle='--', 
                              linewidth=2, label=f'Shield disabled')
                axes[1, 1].legend()
            
            axes[1, 1].set_xlabel('Timesteps')
            axes[1, 1].set_ylabel('Entropy Loss')
            axes[1, 1].set_title(f'{env_name}: Entropy Loss Over Time')
            axes[1, 1].grid(True, alpha=0.3)
        else:
            axes[1, 1].text(0.5, 0.5, 'Entropy data not available', 
                          ha='center', va='center', transform=axes[1, 1].transAxes)
            axes[1, 1].set_title(f'{env_name}: Entropy Loss Over Time')
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        # Print summary statistics
        print(f"\n  Training Summary:")
        print(f"    Total timesteps: {df['time/total_timesteps'].iloc[-1]:.0f}")
        print(f"    Final episode reward (mean): {df['rollout/ep_rew_mean'].iloc[-1]:.2f}")
        print(f"    Final episode length (mean): {df['rollout/ep_len_mean'].iloc[-1]:.2f}")
        print(f"    Best episode reward (mean): {df['rollout/ep_rew_mean'].max():.2f}")
        if shield_disable_timestep is not None:
            print(f"    Shield disabled at timestep: {shield_disable_timestep}")
        
    except Exception as e:
        print(f"  Error creating plot: {e}")
        import traceback
        traceback.print_exc()



        import traceback
        traceback.print_exc()


def train_environment(env_name: str):
    """Train a PPO policy for a single environment."""
    print(f"\n{'='*80}")
    print(f"Training {env_name} (WITH SHIELD)")
    print(f"{'='*80}")
    
    # Create environment-specific directories
    env_dir = OUTPUT_DIR / env_name
    env_dir.mkdir(parents=True, exist_ok=True)
    
    policy_path = env_dir / f"PPO_{env_name}_shielded"
    log_dir = env_dir / "ppo_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    video_dir = env_dir / "videos"
    video_dir.mkdir(parents=True, exist_ok=True)
    plot_path = env_dir / f"{env_name}_training_plot_shielded.png"
    env_image_path = env_dir / f"{env_name}_environment.png"
    
    # Register and create environments
    print(f"\n1. Setting up {NUM_ENVS} environments...")
    register_env(f"./envs/configs/goal_state/{env_name}.yaml")
    
    _num_states_printed = [False]

    def make_env():
        env = gym.make(f"{env_name}-v0")
        env = ImgObsWrapper(env)
        env = ReseedWrapper(env, seeds=[FIXED_SEED])
        env.get_wrapper_attr("add_lava")()
        
        # Create shield with Storm model and safety property
        env.reset()
        storm_model, visited_envs = env.get_wrapper_attr("convert_to_probabilistic_storm")()
        if not _num_states_printed[0]:
            print(f"   Stormvogel model has {len(visited_envs)} states.")
            _num_states_printed[0] = True
        shield = DeltaShield(storm_model, "Pmin=? [F \"lava\"]", delta=SHIELD_DELTA)
        env.get_wrapper_attr("set_shield")(shield)
        
        return env
    
    # Create vectorized environment
    vec_env = DummyVecEnvRenderSubset([make_env for _ in range(NUM_ENVS)], num_env_render=1)
    
    # Add monitoring to track episode statistics for logging
    env = VecMonitor(vec_env, filename=str(log_dir / "monitor"))

    # Add video recording at configured timesteps
    env = VecVideoRecorder(
        env,
        video_folder=str(video_dir),
        record_video_trigger=make_video_trigger(RECORDING_TIMESTEPS, NUM_ENVS),
        video_length=VIDEO_LENGTH,
        name_prefix=env_name,
    )
    
    print(f"   {NUM_ENVS} environments created with shield (δ={SHIELD_DELTA})")
    
    # Save environment image (using first environment from the vectorized env)
    print(f"\n2. Saving environment image...")
    save_env_image(vec_env.envs[0], env_image_path)
    
    # Setup policy
    print(f"\n3. Configuring PPO policy...")
    policy_kwargs = dict(
        features_extractor_class=MinigridFeaturesExtractor,
        features_extractor_kwargs=dict(features_dim=FEATURES_DIM),
    )
    
    # Configure logging with descriptive CSV filename
    csv_logger = CSVOutputFormat(str(log_dir / "progress.csv"))
    human_logger = HumanOutputFormat(sys.stdout)
    ppo_logger = configure(folder=None, format_strings=[])
    ppo_logger.output_formats = [human_logger, csv_logger]
    
    # Create PPO model
    model = PPO(
        "CnnPolicy", 
        env, 
        policy_kwargs=policy_kwargs, 
        verbose=1,
        batch_size=BATCH_SIZE
    )
    model.set_logger(ppo_logger)
    
    print(f"   PPO model initialized")
    
    # Create callback to disable shield at threshold
    shield_callback = ShieldHardCutoffCallback(
        cutoff_timestep=SHIELD_DISABLE_TIMESTEP,
        verbose=1
    )
    
    # Train
    print(f"\n4. Training for {TOTAL_TIMESTEPS:,.0f} timesteps...")
    print(f"   Shield will be disabled at timestep {SHIELD_DISABLE_TIMESTEP:,}...")
    model.learn(total_timesteps=TOTAL_TIMESTEPS, callback=shield_callback)
    
    # Save policy
    print(f"\n5. Saving trained policy...")
    model.save(str(policy_path))
    print(f"   Policy saved to: {policy_path}")
    
    # Create performance plot
    print(f"\n6. Creating performance plot...")
    plot_training_results(
        log_dir, 
        env_name, 
        plot_path,
        shield_disable_timestep=shield_callback.actual_cutoff_timestep
    )
    print(f"   Plot saved to: {plot_path}")
    
    # Cleanup
    env.close()
    
    print(f"\n✓ Completed training for {env_name}")
    
    return shield_callback.actual_cutoff_timestep


def main():
    """Train all goal_state environments with shield."""
    print("="*80)
    print("TRAINING ALL GOAL_STATE ENVIRONMENTS (WITH SHIELD)")
    print("="*80)
    print(f"\nOutput directory: {OUTPUT_DIR.absolute()}")
    print(f"Number of environments: {len(GOAL_STATE_ENVS)}")
    print(f"Environments: {', '.join(GOAL_STATE_ENVS)}")
    print(f"Timesteps per environment: {TOTAL_TIMESTEPS:,.0f}")
    print(f"Fixed seed: {FIXED_SEED}")
    print(f"Parallel environments per training: {NUM_ENVS}")
    print(f"\nShield configuration:")
    print(f"  - Type: DeltaShield")
    print(f"  - Delta: {SHIELD_DELTA}")
    print(f"  - Disable at timestep: {SHIELD_DISABLE_TIMESTEP:,}")
    
    successful = []
    failed = []
    shield_info = {}
    
    for i, env_name in enumerate(GOAL_STATE_ENVS, 1):
        print(f"\n\nProgress: {i}/{len(GOAL_STATE_ENVS)}")
        try:
            disable_timestep = train_environment(env_name)
            successful.append(env_name)
            shield_info[env_name] = disable_timestep
        except Exception as e:
            print(f"\n✗ FAILED to train {env_name}: {e}")
            failed.append(env_name)
            import traceback
            traceback.print_exc()
    
    # Final summary
    print("\n\n" + "="*80)
    print("TRAINING COMPLETE - SUMMARY")
    print("="*80)
    print(f"\n✓ Successfully trained: {len(successful)}/{len(GOAL_STATE_ENVS)}")
    for env_name in successful:
        disable_ts = shield_info.get(env_name)
        if disable_ts:
            print(f"  - {env_name} (shield disabled at {disable_ts} timesteps)")
        else:
            print(f"  - {env_name} (shield remained active)")
    
    if failed:
        print(f"\n✗ Failed: {len(failed)}/{len(GOAL_STATE_ENVS)}")
        for env_name in failed:
            print(f"  - {env_name}")
    
    print(f"\nAll results saved to: {OUTPUT_DIR.absolute()}")


if __name__ == "__main__":
    main()
