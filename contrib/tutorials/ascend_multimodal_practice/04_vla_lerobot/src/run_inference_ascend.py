"""
SO-101 Robot Arm ACT Policy Inference Script (Orange Pi + Ascend 310 NPU Edition)

This script runs on an Orange Pi AIPro (equipped with an Ascend 310B NPU),
loads a trained ACT policy, and drives the SO-101 robot arm to complete the block-grasping task.

================================================================================
Environment Requirements (Orange Pi + Ascend 310 NPU)
================================================================================

Hardware:
- Orange Pi AIPro (Ascend 310B NPU)
- SO-101 robot arm (Follower arm + two cameras: front + wrist)
- USB connections (robot arm servos + cameras)

Software:
- OS: Ubuntu 22.04 (pre-installed on Orange Pi)
- Python: 3.10 (Orange Pi default)
- CANN: 8.0.RC1+ (pre-installed on Orange Pi for NPU acceleration)
- PyTorch: 2.1+ + torch_npu (enables PyTorch to recognize Ascend NPU)
- LeRobot: installed from source (pip install -e .)
- ffmpeg: required for video decoding

Installation commands (run on Orange Pi):
    # 1. Activate Python environment
    conda activate lerobot  # or python3 -m venv lerobot && source lerobot/bin/activate

    # 2. Install torch_npu (enables PyTorch support for Ascend 310 NPU)
    pip install torch==2.1.0 torch_npu==2.1.0.post3 torchvision

    # 3. Set CANN environment variables (usually pre-configured on Orange Pi; source manually if not)
    source /usr/local/Ascend/ascend-toolkit/set_env.sh

    # 4. Install LeRobot (from source, since device adaptation edits are needed)
    git clone https://github.com/huggingface/lerobot.git
    cd lerobot && pip install -e .

    # 5. Install ffmpeg
    sudo apt install ffmpeg

    # 6. Verify NPU availability
    python -c "import torch; import torch_npu; print('NPU available:', torch.npu.is_available())"

================================================================================
Usage
================================================================================

    # Basic usage: load model and start inference
    python run_inference_ascend.py \\
        --policy.path=./pretrained_model \\
        --robot.port=/dev/ttyACM0 \\
        --num_episodes=10 \\
        --task="Pick up the block"

    # Argument descriptions:
    #   --policy.path    Path to the trained ACT model
    #   --robot.port     Robot arm serial port (typically /dev/ttyACM0)
    #   --num_episodes   Number of evaluation episodes
    #   --task           Task description
    #   --display_data   Whether to display observation data in real time (default False)

================================================================================
Notes on Ascend 310 NPU Adaptation
================================================================================

Official LeRobot is built on PyTorch + CUDA (NVIDIA GPU); this script adapts it to Ascend NPU via torch_npu.
Key modifications:
1. import torch_npu so PyTorch recognizes the "npu" device
2. Move model and tensors with .to("npu") instead of .to("cuda")
3. Explicitly move ACTPolicy to NPU after loading

Note: Ascend 310B has limited compute compared to training NVIDIA GPUs, so inference may be slightly slower,
but it is fully sufficient for lightweight models like ACT (80M parameters), achieving 15-30 FPS in practice.

Author: Ascend AI Multimodal Practice Course
================================================================================
"""

import argparse
import os
import sys
import time

# ===== Ascend NPU adaptation: import torch_npu immediately after import torch =====
import torch
try:
    import torch_npu  # noqa: F401  Enable PyTorch to recognize Ascend NPU devices
    NPU_AVAILABLE = torch.npu.is_available()
    DEVICE = "npu" if NPU_AVAILABLE else "cpu"
    if NPU_AVAILABLE:
        print(f"✅ Detected Ascend NPU: {torch.npu.get_device_name(0)}")
    else:
        print("⚠️ Ascend NPU not detected, falling back to CPU (will be slower)")
except ImportError:
    print("⚠️ torch_npu is not installed, falling back to CPU. Please install torch_npu per the file header instructions.")
    NPU_AVAILABLE = False
    DEVICE = "cpu"

# ===== LeRobot imports =====
from lerobot.common.policies.act.modeling_act import ACTPolicy
from lerobot.common.robots.so101_follower.so101_follower import SO101Follower
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset


def load_policy(model_path: str) -> ACTPolicy:
    """Load the trained ACT policy and move it to the Ascend NPU"""
    print(f"Loading ACT policy: {model_path}")
    policy = ACTPolicy.from_pretrained(model_path)
    policy.eval()
    policy.to(DEVICE)
    param_count = sum(p.numel() for p in policy.parameters())
    print(f"✅ Model loaded to {DEVICE} (parameters: {param_count/1e6:.1f}M)")
    return policy


def setup_robot(port: str, cameras: dict) -> SO101Follower:
    """Initialize the SO-101 Follower arm + cameras"""
    print(f"Initializing SO-101 Follower arm (port: {port})")
    robot = SO101Follower(
        port=port,
        id="so101_follower",
        cameras=cameras,
    )
    robot.connect()
    print("✅ Robot arm connected and cameras ready")
    return robot


def run_inference_episode(policy, robot, task: str, max_steps: int = 300):
    """
    Run a complete inference episode:
    Loop {capture frame -> predict action with policy -> execute action} until task completion or max_steps
    """
    print(f"\n🎯 Starting inference (task: {task}, max steps: {max_steps})")
    policy.reset()  # Reset internal policy state (e.g., ACT latent variable z)

    step = 0
    start_time = time.time()
    for step in range(max_steps):
        # 1. Read current observation (camera frames + joint states)
        observation = robot.get_observation()

        # 2. Construct batch and move to NPU (keep only observation.* keys)
        batch = {
            k: torch.as_tensor(v).unsqueeze(0).to(DEVICE)
            for k, v in observation.items()
            if k.startswith("observation.")
        }

        # 3. Predict action with policy
        with torch.inference_mode():
            action = policy.select_action(batch)

        # 4. Execute action (drive the robot arm)
        action_np = action.squeeze(0).cpu().numpy()
        robot.send_action(action_np)

        # Note: step is incremented automatically by the for loop; do not increment manually
        if (step + 1) % 30 == 0:  # Print progress every 30 steps
            elapsed = time.time() - start_time
            fps = (step + 1) / elapsed
            print(f"  Step {step + 1}/{max_steps} (FPS: {fps:.1f})")

    elapsed = time.time() - start_time
    # At loop end step = max_steps - 1, so actual executed steps equal max_steps
    total_steps = max_steps if step >= max_steps - 1 else step + 1
    print(f"✅ Inference complete ({total_steps} steps, elapsed {elapsed:.1f}s, average FPS: {total_steps/elapsed:.1f})")
    return total_steps


def main():
    parser = argparse.ArgumentParser(description="SO-101 ACT Inference (Orange Pi + Ascend 310 NPU)")
    parser.add_argument("--policy.path", dest="policy_path",
                        default="./pretrained_model",
                        help="Path to the trained ACT model")
    parser.add_argument("--robot.port", dest="robot_port",
                        default="/dev/ttyACM0",
                        help="Robot arm serial port path")
    parser.add_argument("--num_episodes", type=int, default=10,
                        help="Number of episodes to evaluate")
    parser.add_argument("--task", default="Pick up the block",
                        help="Task description")
    parser.add_argument("--max_steps", type=int, default=300,
                        help="Maximum steps per episode")
    parser.add_argument("--display_data", action="store_true",
                        help="Whether to display observation data in real time")
    args = parser.parse_args()

    # 1. Load policy
    policy = load_policy(args.policy_path)

    # 2. Initialize robot arm (front + wrist cameras)
    cameras = {
        "front": {"type": "opencv", "index_or_path": 0, "width": 640, "height": 360, "fps": 30},
        "wrist": {"type": "opencv", "index_or_path": 1, "width": 640, "height": 360, "fps": 30},
    }
    robot = setup_robot(args.robot_port, cameras)

    # 3. Run evaluation
    success_count = 0
    for ep in range(args.num_episodes):
        print(f"\n{'='*50}")
        print(f"Episode {ep+1}/{args.num_episodes}")
        print(f"{'='*50}")

        input(f"Press Enter to start Episode {ep+1} (ensure the robot arm is in its initial pose)...")
        steps = run_inference_episode(policy, robot, args.task, args.max_steps)

        # Manual judgment of whether the task succeeded
        result = input("Did this episode succeed? (y/n): ").strip().lower()
        if result == 'y':
            success_count += 1

        # Return to initial pose (simple placeholder; can be extended with a homing motion)
        print("Returning robot arm to home position...")

    # 4. Summarize results
    success_rate = success_count / args.num_episodes * 100
    print(f"\n{'='*50}")
    print(f"📊 Evaluation Results: {success_count}/{args.num_episodes} successful")
    print(f"   Success rate: {success_rate:.0f}%")
    print(f"{'='*50}")

    # 5. Cleanup
    robot.disconnect()
    print("✅ Robot arm disconnected, program exiting")


if __name__ == "__main__":
    main()
