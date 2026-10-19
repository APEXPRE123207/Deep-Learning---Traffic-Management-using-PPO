# Deep Learning Traffic Management using TF-Agents PPO

A 2D Reinforcement Learning traffic simulator where a Proximal Policy Optimization (PPO) agent manages traffic lights across a realistic 15-intersection urban district to minimize vehicle waiting times and avoid gridlock.

Implemented using **TensorFlow TF-Agents PPO** (`ppo_clip_agent.PPOClipAgent` with multi-headed categorical actor distribution and value networks), coupled with a full Pygame microscopic traffic simulation.

---

## Key Features

- **15-Intersection District Network:** A rich graph of arterial, collector, and residential roads with 15 independently signaled junctions and bi-directional lanes.
- **Microscopic Traffic Simulation:** Realistic acceleration, deceleration, strict car-following safety buffers, stopping lines, route navigation, and despawning.
- **Emergency Vehicles (Ambulances):** Spawn with priority, move at higher speeds, and incur significant waiting penalties if delayed by suboptimal signal timing.
- **Factorized Action Space:** Independent binary switching decisions for all 15 junctions (`0` = maintain current green phase, `1` = switch to next phase).
- **180-Dimensional Observation Space:** 12 normalized features per intersection capturing 4 directional queues, 4 green signal states, phase timers, and directional ambulance indicators.
- **Rigorous Benchmark Evaluation:** Evaluates controllers under identical deterministic seeds comparing the baseline Fixed-Time controller against the trained TF-Agents PPO policy.
- **Interactive Visualization:** Pygame-based GUI supporting Manual control (clicking junctions) and trained AI control.

---

## Team Demonstration Roles (3-Person Structure)

| Role | Member Responsibilities | Primary Code Modules |
| :--- | :--- | :--- |
| **Person 1: Environment & Simulation** | Pygame traffic simulation, road geometry, vehicle physics, observation extractor, and TF-Agents `PyEnvironment` adapter. | `road_network.py`, `vehicle.py`, `simulation_manager.py`, `tf_traffic_env.py` |
| **Person 2: RL Agent & Training Pipeline** | TF-Agents PPO architecture, actor/value networks, on-policy replay buffers, trajectory collection driver, and training checkpoints. | `tf_ppo_agent.py`, `train.py`, `environment.yml` |
| **Person 3: Evaluation & Visualization** | Fixed-time baseline, benchmark evaluation, Pygame inference integration, metric logging, and plotting. | `main.py`, `evaluate_comparison.py`, `evaluation/` |

---

## Environment Setup (Conda Environment)

A dedicated Conda environment using **Python 3.10**, **TensorFlow 2.15**, **TF-Agents 0.19**, and **TensorFlow Probability 0.23** is recommended.

### Setup Steps

```bash
# 1. Create a clean Python 3.10 environment
conda create -n tfagents-traffic python=3.10 -y
conda activate tfagents-traffic

# 2. Install dependencies
pip install -r requirements.txt
pip install --no-deps tf-agents==0.19.0
```

> **Why `--no-deps` for `tf-agents`?**
> The `tf-agents 0.19.0` PyPI metadata rigidly pinned `pygame==2.1.3`, which lacks binary wheels for modern Windows environments and conflicts with newer Pygame versions. All required runtime dependencies (`absl-py`, `cloudpickle`, `gin-config`, `tensorflow-probability`, `tf-keras`) are installed via `requirements.txt`, allowing `tf-agents` to run cleanly.

---

## Usage Guide

### 1. Training the TF-Agents PPO Agent

Train the PPO agent on the 15-intersection traffic district:

```bash
# Train from scratch (default: 200 episodes)
python train.py

# Quick test run (e.g., 10 episodes)
python train.py --episodes 10

# Smoke test with shorter episode limits
python train.py --episodes 5 --max-steps-per-episode 100

# Resume training from latest checkpoint
python train.py --resume

# Terminal-only mode (skips post-training plot generation)
python train.py --no-plot
```

**Artifacts Generated:**
- Checkpoints: `models/tfagents/checkpoints/`
- Exported Policy: `models/tfagents/policy/` (SavedModel format)
- Training Log: `models/tfagents/train_log.csv`
- Training Curves: `models/tfagents/evaluation/training_curves.png`

---

### 2. Running Interactive Pygame Simulator

Demonstrate the simulation interactively in manual mode or with the trained AI:

```bash
# 1. Manual Control (Click on any intersection to toggle phase)
python main.py

# 2. AI Mode (Runs trained TF-Agents PPO policy)
python main.py --ai

# 3. AI Mode with deterministic (argmax) greedy policy
python main.py --ai --greedy
```

**Interactive Controls:**
- `Mouse Click`: Toggle signal phase of closest intersection (Manual mode)
- `SPACE`: Pause / Resume simulation
- `R`: Reset simulation
- `ESC` / `Q`: Exit

---

### 3. Controller Benchmark Evaluation

Run a reproducible, controlled benchmark comparing the Baseline Fixed-Time controller against the trained TF-Agents PPO policy:

```bash
# Run benchmark across 5 episodes (500 steps each)
python evaluate_comparison.py --episodes 5 --steps-per-episode 500

# Quick evaluation smoke test (2 episodes, 50 steps each)
python evaluate_comparison.py --episodes 2 --steps-per-episode 50
```

**Generated Outputs:**
- `evaluation/evaluation_metrics.csv` (Per-episode wait times, queues, throughput, rewards)
- `evaluation/comparison_summary.csv` (Mean +/- std across all metrics)
- `evaluation/waiting_time_comparison.png` (Waiting time bar chart)
- `evaluation/throughput_comparison.png` (Throughput comparison chart)
- `evaluation/reward_comparison.png` (Reward comparison chart)
- `evaluation/comprehensive_comparison.png` (Multi-panel comparison figure)
- `evaluation/evaluation_report.md` (Markdown benchmark report)

---

### 4. Running the Automated Test Suite

```bash
python -m unittest test_tfagents_migration.py
```

Tests verify:
- Core Pygame simulation integrity and intersection phase transitions
- 180-dim observation extractor normalization and finite values
- Fixed-Time controller action protocol
- TF-Agents `PyEnvironment` adapter specs, reset, and step logic
- TF-Agents PPO network initialization, sampling, and checkpoint save/restore

---

## Project Structure

```
TrafficSignalSystem/
├── environment.yml                  # Conda environment definition (Python 3.10 + TF-Agents)
├── requirements.txt                 # Pinned dependencies for TF-Agents and Pygame
│
├── tf_traffic_env.py                # TF-Agents PyEnvironment adapter & Observation Extractor
├── tf_ppo_agent.py                  # TF-Agents PPO Agent (Actor/Value nets, Checkpoint/Export)
├── train.py                         # TF-Agents PPO training pipeline
├── main.py                          # Interactive Pygame simulation (Manual and AI modes)
├── evaluate_comparison.py           # Controller benchmark evaluation harness
├── test_tfagents_migration.py       # Automated unit test suite
│
├── simulation_manager.py            # Simulation state and vehicle orchestrator
├── road_network.py                  # 15-intersection district graph & traffic lights
├── vehicle.py                       # Kinematic vehicle model & ambulance logic
├── traffic_light.py                 # Signal heads and rendering
├── settings.py                      # Simulation constants, geometry, and timings
│
├── models/                          # Saved models and checkpoints
│   └── tfagents/
│       ├── checkpoints/             # TF-Agents training checkpoints
│       ├── policy/                  # Exported standalone SavedModel policy
│       └── evaluation/              # Training curve plots
│
└── evaluation/                      # Evaluation CSVs, plots, and markdown reports
    ├── evaluation_metrics.csv
    ├── comparison_summary.csv
    ├── comprehensive_comparison.png
    └── evaluation_report.md
```

---

## License

This project is licensed under the terms described in the [LICENSE](LICENSE) file.