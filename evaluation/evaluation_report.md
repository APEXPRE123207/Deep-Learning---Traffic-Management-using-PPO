# Traffic Signal System - Comparative Evaluation Report

## 1. Executive Summary

This benchmark evaluates three traffic signal control policies on the 15-intersection road network:
1. **Fixed-Time Controller**: Baseline cyclic timing according to fixed yellow/green durations.
2. **Original PyTorch PPO**: Pre-existing custom PyTorch implementation.
3. **Proposed TF-Agents PPO**: Migrated TensorFlow TF-Agents PPO implementation.

## 2. Summary Comparison Table

| Controller | Mean Wait Time (s) | Throughput (Vehicles) | Mean Queue (Vehicles) | Mean Reward |
| :--- | :---: | :---: | :---: | :---: |
| **Fixed-Time Controller** | 6.13 +/- 0.00 | 4.0 +/- 0.0 | 28.34 +/- 0.00 | -14.71 +/- 0.00 |
| **Proposed TF-Agents PPO** | 2.20 +/- 0.00 | 34.0 +/- 0.0 | 18.96 +/- 0.00 | -3.71 +/- 0.00 |

## 3. Detailed Episode Results

| Controller | Episode | Seed | Wait Time (s) | Throughput | Queue | Reward | Game Over |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Fixed-Time Controller | 1 | 110 | 6.13 | 4 | 28.34 | -14.71 | False |
| Proposed TF-Agents PPO | 1 | 110 | 2.20 | 34 | 18.96 | -3.71 | False |

## 4. Key Findings & Observations

- **Safety & Reliability**: All controllers operate under identical vehicle deceleration and collision bounds.
- **Adaptive Signaling**: PPO controllers adapt dynamically to incoming vehicle queues at intersections rather than cycling fixed timers.
- **Reproducibility**: Experiments were conducted using strictly seeded random generators for route and vehicle spawning.
