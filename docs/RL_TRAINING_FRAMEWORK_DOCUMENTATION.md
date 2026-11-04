# Scientific Documentation of the PULSE Reinforcement Learning Training Framework
## Adaptive Duty-Cycling for Hybrid UWB–IMU Indoor Localization

---

**Author:** PULSE Advanced Research & AI Engineering Team  
**Affiliation:** IRISA / INRIA Research Group  
**Target Audience:** PhD Researchers, Research Engineers, and Roboticists  
**Version:** 3.0.0 (Production / Protocol v3)  
**Date:** November 2026  
**Document Classification:** Technical Reference & Scientific Monograph  

---

### Abstract
This document provides an exhaustive, mathematically rigorous, and code-anchored scientific analysis of the Reinforcement Learning (RL) training subsystem integrated into the PULSE. The primary objective of this framework is the autonomous optimization of the Pareto trade-off between decimetric localization accuracy and sensor energy conservation in resource-constrained wearable Internet of Things (IoT) tags. By dynamically scheduling the Ultra-Wideband (UWB) active window and Inertial Measurement Unit (IMU) dead-reckoning duration on a specialized Kalman filter (`DutyCycleUwbImuFusionNaAekf2Algorithm`), the system achieves significant energy reduction while preventing filter divergence. 

To serve as a foundational guide for researchers with or without prior background in Reinforcement Learning, this monograph introduces the theoretical paradigms of sequential decision-making from first principles before providing a line-by-line examination of the environment representation, state space feature engineering, continuous/discrete action spaces, multi-objective reward engineering, and five distinct agent architectures: Proximal Policy Optimization (PPO), Soft Actor-Critic (SAC), Double Dueling Deep Q-Networks (DoubleDQN), Recurrent Gated Recurrent Unit Actor-Critic (RecurrentGRU), and domain-specific heuristic baselines. Complete execution flows, network socket protocols (Protocol v3), hyperparameter sensitivity analyses, and architectural audits are thoroughly documented.

**Keywords:** Reinforcement Learning, Ultra-Wideband (UWB), Inertial Measurement Unit (IMU), Sensor Fusion, Duty-Cycling, Extended Kalman Filter, Proximal Policy Optimization, Soft Actor-Critic, Double DQN, Multi-Objective Optimization, Energy Efficiency.

---

## Table of Contents
1. [Introduction: The Physical and Computational Challenge](#1-introduction-the-physical-and-computational-challenge)
2. [Reinforcement Learning Foundations for New Researchers](#2-reinforcement-learning-foundations-for-new-researchers)
   - 2.1 The Agent-Environment Interaction Paradigm
   - 2.2 Mathematical Formulation of Markov Decision Processes (MDP)
   - 2.3 Value Functions, Action-Value Functions, and the Bellman Equation
   - 2.4 Policy Paradigms: Value-Based, Policy Gradients, and Actor-Critic
   - 2.5 On-Policy vs. Off-Policy Learning and the Exploration-Exploitation Dilemma
3. [Overall RL Training Subsystem Architecture](#3-overall-rl-training-subsystem-architecture)
   - 3.1 Decoupled Co-Simulation Architecture
   - 3.2 Dual Operating Modes: Networked TCP (Protocol v3) vs. In-Process Engine
   - 3.3 The Core File Hierarchy and Subsystem Modules
4. [Training Environment and Problem Formulation (`PulseDutyCycleEnv`)](#4-training-environment-and-problem-formulation-pulsedutycycleenv)
   - 4.1 Two-Tier Temporal Hierarchy: Macro-Steps vs. Micro-Steps
   - 4.2 Dynamic Horizon: Fixed $K$ vs. Cycle-Synchronized $K$
   - 4.3 Episode Lifecycle, Boundary Conditions, and Termination Criteria
   - 4.4 Environmental Stochasticity and Partial Observability (POMDP)
5. [State-Space Definition and Feature Engineering (`ObservationExtractor`)](#5-state-space-definition-and-feature-engineering-observationextractor)
   - 5.1 The 16-Dimensional Observation Vector: Comprehensive Inventory
   - 5.2 Mathematical Formulation of Feature Extraction
   - 5.3 Normalization, Bounding, and Numerical Stability
   - 5.4 State Representation Advantages, Limitations, and Observability Analysis
6. [Action-Space Formulation and Decision-Making](#6-action-space-formulation-and-decision-making)
   - 6.1 The Physical Semantics of Actions
   - 6.2 Continuous Action Space (2D Box)
   - 6.3 Discrete Action Space (Categorical Grid)
   - 6.4 Translation to Extended Kalman Filter Dynamics (`DutyCycleUwbImuFusionNaAekf2Algorithm`)
   - 6.5 The Sequential Decision-Making Cycle
7. [Multi-Objective Reward Engineering (`DutyCycleRewardCalculator`)](#7-multi-objective-reward-engineering-dutycyclerewardcalculator)
   - 7.1 Mathematical Formulation of the Composite Reward
   - 7.2 Decomposition and Scientific Role of Reward Components
   - 7.3 Reference Energy Baselines: Always-UWB vs. IMU-Only
   - 7.4 Hyperparameter Sensitivity, Reward Hacking Risks, and Pareto Balancing
8. [Comprehensive Hyperparameter and Configuration Inventory](#8-comprehensive-hyperparameter-and-configuration-inventory)
   - 8.1 Environmental and Temporal Parameters
   - 8.2 Reward Formulation Weights
   - 8.3 Learning and Optimization Hyperparameters Across Algorithms
9. [Implemented RL Philosophies and Model Zoo](#9-implemented-rl-philosophies-and-model-zoo)
   - 9.1 Model 1: Proximal Policy Optimization (`PPOAgent`)
   - 9.2 Model 2: Soft Actor-Critic (`SACAgent`)
   - 9.3 Model 3: Double Dueling Deep Q-Network (`DoubleDQNAgent`)
   - 9.4 Model 4: Recurrent Gated Recurrent Unit (`RecurrentGRUAgent`)
   - 9.5 Model 5: Domain Heuristic Controller (`AdaptiveHeuristicAgent`)
   - 9.6 Model 6: Static Baselines (`FixedSchedule`, `AlwaysUWB`, `AlwaysIMU`)
   - 9.7 Scientific Comparison Matrix
10. [Training Statistics, Telemetry, and Diagnostics](#10-training-statistics-telemetry-and-diagnostics)
    - 10.1 Real-Time Macro-Step Metrics
    - 10.2 Episode Summary Telemetry
    - 10.3 Cumulative Total Energy Benchmarking
    - 10.4 Live Telemetry and GUI Reflection
11. [Model Lifecycle, Persistence, and Evaluation](#11-model-lifecycle-persistence-and-evaluation)
    - 11.1 Checkpointing Protocol
    - 11.2 Deterministic Evaluation Mode
    - 11.3 Inter-Session Knowledge Retention
12. [Mermaid System Diagrams and Process Visualizations](#12-mermaid-system-diagrams-and-process-visualizations)
13. [Critical Review, Implementation Audit, and Research Roadmap](#13-critical-review-implementation-audit-and-research-roadmap)
    - 13.1 Identified Architectural Strengths
    - 13.2 Technical Limitations and Observability Bottlenecks
    - 13.3 Prioritized Scientific Recommendations
14. [References](#14-references)

---

## 1. Introduction: The Physical and Computational Challenge

Accurate indoor localization is an indispensable cornerstone for autonomous mobile robotics, industrial asset tracking, smart healthcare, and emergency response systems. In satellite-denied indoor environments, Ultra-Wideband (UWB) radio frequency technology has emerged as the premier ranging mechanism due to its sub-nanosecond pulse emissions, providing centimeter-level time-of-flight (ToF) distance estimations. 

However, UWB transceivers (such as the Decawave DW1000) introduce substantial power penalties. During active two-way ranging (TWR), active transmission and reception radio stages draw between $100\text{ mW}$ and $180\text{ mW}$. Conversely, Micro-Electro-Mechanical Systems (MEMS) Inertial Measurement Units (IMUs)—comprising 3-axis accelerometers and 3-axis gyroscopes—consume negligible power (typically $< 15\text{ mW}$ to $20\text{ mW}$), operating at high sampling rates ($100\text{ Hz} - 1000\text{ Hz}$). 

```
                                +---------------------------+
                                |  Mobile Tracking Device   |
                                +---------------------------+
                                              |
                     +------------------------+------------------------+
                     |                                                 |
                     v                                                 v
         +-----------------------+                         +-----------------------+
         |  UWB Transceiver      |                         |  MEMS 6-DOF IMU       |
         |  (e.g., DW1000)       |                         |  (Accel + Gyro)       |
         +-----------------------+                         +-----------------------+
         | • Accuracy: 5 - 15 cm |                         | • Accuracy: High rate |
         | • Power: 100 - 180 mW |                         | • Power: ~15 - 20 mW  |
         | • Issue: High battery |                         | • Issue: Quadratic    |
         |   drain, NLOS bias    |                         |   dead-reckon drift   |
         +-----------------------+                         +-----------------------+
```

While IMU dead-reckoning provides continuous, low-latency relative motion tracking, open-loop kinematic double-integration of noisy accelerometer biases induces super-linear position drift error growth:
$$\Delta \mathbf{p}(t) \approx \frac{1}{2} \mathbf{b}_a t^2 + \iint \mathbf{w}_a(\tau) \, d\tau d\tau$$
where $\mathbf{b}_a$ is the uncompensated accelerometer bias and $\mathbf{w}_a$ represents stochastic zero-mean Gaussian noise. Consequently, pure IMU dead-reckoning experiences unbounded divergence within seconds.

### The Duty-Cycling Dilemma
To achieve prolonged operational lifespans (months to years on compact lithium-ion button cells) without sacrificing decimetric positional accuracy, tracking systems must employ **adaptive duty-cycling**. In a duty-cycled regime, the power-hungry UWB transceiver is repeatedly toggled between active ranging and ultra-low-power idle/sleep modes. 

The core optimization problem lies in determining:
1. **The Duty-Cycle Period ($T_{\text{cycle}}$ or `DUTY_CYCLE_PERIOD`):** The total time horizon (in seconds) of one cyclic scheduling window.
2. **The IMU-Only Ratio ($\rho_{\text{imu}}$ or `IMU_ONLY_PORCENTAGE`):** The fraction of $T_{\text{cycle}}$ during which the UWB radio is completely deactivated, leaving the tag to rely exclusively on low-power IMU dead-reckoning.

If the agent selects an excessively aggressive IMU-only percentage ($\rho_{\text{imu}} \to 1.0$) or an overly elongated period ($T_{\text{cycle}} > 10\text{ s}$), positional uncertainty explodes, leading to filter covariance divergence and lost tracking. Conversely, conservative schedules ($\rho_{\text{imu}} \to 0.0$) exhaust tag battery reserves prematurely. Furthermore, optimal parameters are non-stationary: when the tag is stationary or moving along a rectilinear trajectory, dead-reckoning errors grow slowly, permitting high sleep ratios; during rapid cornering, rotational accelerations, or non-line-of-sight (NLOS) anchor occlusions, frequent UWB corrections become vital.

Because manual heuristics fail to generalize across diverse operational dynamics, indoor geometries, and noise profiles, the PULSE framework formulates this multi-objective trade-off as a **Sequential Decision-Making Problem solved via Reinforcement Learning**.

---

## 2. Reinforcement Learning Foundations for New Researchers

This section establishes the formal foundations of Reinforcement Learning (RL) from first principles, ensuring researchers with limited prior exposure can understand every algorithmic derivation implemented within the codebase.

### 2.1 The Agent-Environment Interaction Paradigm
Reinforcement Learning is a mathematical framework wherein an autonomous entity (the **Agent**) learns optimal behavioral policies through trial-and-error interactions with a dynamical system (the **Environment**).

```
                      +-------------------+
                      |       Agent       |
                      |  (Neural Network) |
                      +-------------------+
                        /               ^
       Action a_t      /                 \  State s_t,
      (Schedule Params)                   \ Reward R_t
                      v                   /
              +-------------------------------+
              |          Environment          |
              |  (PULSE Simulation / Worker)  |
              +-------------------------------+
```

At discrete time intervals $t$:
1. The agent observes the current representation of the environment, termed the **State** or **Observation** ($s_t \in \mathcal{S}$).
2. Conditioned on $s_t$, the agent selects an **Action** ($a_t \in \mathcal{A}$) according to its decision rule, termed the **Policy** ($\pi$).
3. The environment processes $a_t$, transitions to a subsequent state ($s_{t+1} \in \mathcal{S}$), and emits a scalar feedback signal termed the **Reward** ($R_{t+1} \in \mathbb{R}$).
4. The agent updates its internal parameters to maximize the expected cumulative sum of discounted future rewards.

### 2.2 Mathematical Formulation of Markov Decision Processes (MDP)
Formally, classical RL assumes the environment satisfies the Markov property: the future state $s_{t+1}$ depends solely on the immediate state $s_t$ and action $a_t$, independent of the historical trajectory $s_0, a_0, \dots, s_{t-1}, a_{t-1}$. 

An MDP is defined by the 5-tuple:
$$\mathcal{M} = \langle \mathcal{S}, \mathcal{A}, \mathcal{P}, \mathcal{R}, \gamma \rangle$$

- $\mathcal{S}$ is the **State Space**: The set of all valid environmental configurations.
- $\mathcal{A}$ is the **Action Space**: The set of all permissible control decisions.
- $\mathcal{P}: \mathcal{S} \times \mathcal{A} \times \mathcal{S} \to [0, 1]$ is the **Transition Probability Function**:
  $$\mathcal{P}(s' \mid s, a) = \mathbb{P}(S_{t+1} = s' \mid S_t = s, A_t = a)$$
- $\mathcal{R}: \mathcal{S} \times \mathcal{A} \times \mathcal{S} \to \mathbb{R}$ is the **Reward Function**, dictating the expected immediate scalar return:
  $$R_t = \mathcal{R}(s_t, a_t, s_{t+1})$$
- $\gamma \in [0, 1)$ is the **Discount Factor**: A mathematical scalar prioritizing immediate rewards over temporally distant rewards, preventing infinite returns in non-terminating horizons:
  $$G_t = \sum_{k=0}^{\infty} \gamma^k R_{t+k+1}$$
  where $G_t$ is termed the **Discounted Return**.

### 2.3 Value Functions, Action-Value Functions, and the Bellman Equation
To evaluate the quality of being in a specific state or taking a specific action, RL defines two fundamental expectation functions under policy $\pi$:

#### State-Value Function $V^\pi(s)$:
The expected discounted return starting from state $s$ and following policy $\pi$ thereafter:
$$V^\pi(s) = \mathbb{E}_\pi \left[ G_t \mid S_t = s \right] = \mathbb{E}_\pi \left[ \sum_{k=0}^\infty \gamma^k R_{t+k+1} \;\middle|\; S_t = s \right]$$

#### Action-Value Function $Q^\pi(s, a)$:
The expected discounted return starting from state $s$, executing arbitrary action $a$, and subsequently adhering to policy $\pi$:
$$Q^\pi(s, a) = \mathbb{E}_\pi \left[ G_t \mid S_t = s, A_t = a \right]$$

These functions satisfy recursive relationships known as the **Bellman Expectation Equations**:
$$V^\pi(s) = \sum_{a \in \mathcal{A}} \pi(a \mid s) \sum_{s' \in \mathcal{S}} \mathcal{P}(s' \mid s, a) \left[ \mathcal{R}(s, a, s') + \gamma V^\pi(s') \right]$$
$$Q^\pi(s, a) = \sum_{s' \in \mathcal{S}} \mathcal{P}(s' \mid s, a) \left[ \mathcal{R}(s, a, s') + \gamma \sum_{a' \in \mathcal{A}} \pi(a' \mid s') Q^\pi(s', a') \right]$$

Under the optimal policy $\pi^*$, the **Bellman Optimality Equation** for $Q^*(s, a)$ guarantees:
$$Q^*(s, a) = \sum_{s' \in \mathcal{S}} \mathcal{P}(s' \mid s, a) \left[ \mathcal{R}(s, a, s') + \gamma \max_{a'} Q^*(s', a') \right]$$

### 2.4 Policy Paradigms: Value-Based, Policy Gradients, and Actor-Critic
RL algorithms fall into three distinct conceptual methodologies:

```
+-----------------------------------------------------------------------------------+
|                            Reinforcement Learning                                 |
+-----------------------------------------------------------------------------------+
           |                                                      |
           v                                                      v
  +--------------------+                                 +--------------------+
  |    Value-Based     |                                 |   Policy-Based     |
  |  (e.g., DoubleDQN) |                                 |  (Direct Search)   |
  +--------------------+                                 +--------------------+
           |                                                      |
           |   Q(s, a) -> Greedy Argmax                           |  Gradient Ascent
           |                                                      |
           +--------------------------+---------------------------+
                                      |
                                      v
                           +--------------------+
                           |    Actor-Critic    |
                           |  (PPO, SAC, GRU)   |
                           +--------------------+
                           | Actor: pi_theta(a|s)|
                           | Critic: V_phi(s)   |
                           | or Q_phi(s, a)     |
                           +--------------------+
```

1. **Value-Based Methods (e.g., Q-Learning, DQN):**
   The agent models $Q(s, a)$ via a function approximator (e.g., Deep Neural Network). Decisions are made deterministically by choosing the greedy action: $a^* = \arg\max_a Q(s, a)$. These methods naturally handle discrete action spaces.
2. **Policy Gradient Methods (e.g., REINFORCE):**
   The policy is explicitly parameterized by weights $\theta$ as $\pi_\theta(a \mid s)$. The parameters are updated by ascending the gradient of expected return $\nabla_\theta J(\theta)$ according to the Policy Gradient Theorem:
   $$\nabla_\theta J(\theta) = \mathbb{E}_{\pi_\theta} \left[ \nabla_\theta \log \pi_\theta(a \mid s) Q^{\pi_\theta}(s, a) \right]$$
3. **Actor-Critic Methods (e.g., PPO, SAC):**
   These architectures synthesize both paradigms. An **Actor** network $\pi_\theta(a \mid s)$ parameterizes the behavioral distribution, while a **Critic** network $V_\phi(s)$ or $Q_\phi(s, a)$ models the baseline state or action values, dramatically reducing gradient variance.

### 2.5 On-Policy vs. Off-Policy Learning and the Exploration-Exploitation Dilemma
- **On-Policy (e.g., PPO):** The agent evaluates and updates the exact policy $\pi_\theta$ that generated the interaction data. Collected rollouts must be discarded after policy updates, requiring high sample counts but exhibiting stable convergence.
- **Off-Policy (e.g., SAC, DoubleDQN):** The agent evaluates and improves a target policy $\pi$ using transitions generated by historical or exploratory behavioral policies $\beta$, stored in a persistent **Replay Buffer** $\mathcal{D}$. This provides superior sample efficiency.
- **Exploration vs. Exploitation:**
  - *Exploration:* Choosing sub-optimal or stochastic actions to discover high-reward trajectories and acquire state coverage.
  - *Exploitation:* Selecting the best-known action to maximize return based on current knowledge.
  - Implemented strategies include $\epsilon$-greedy decaying schedules (DoubleDQN), continuous Gaussian stochasticity with entropy bonuses (PPO), and automatic maximum-entropy temperature optimization (SAC).

---

## 3. Overall RL Training Subsystem Architecture

The PULSE RL subsystem is designed as an isolated, modular architecture separating the physics simulation and Extended Kalman Filtering engines from the machine learning optimization algorithms.

### 3.1 Decoupled Co-Simulation Architecture
RL optimization operates in an isolated workspace where training experiments do not perturb active user sessions in the primary graphical application (`LocalizationApp`).

```
+-----------------------------------------------------------------------------------+
|                               PULSE Architecture                                  |
+-----------------------------------------------------------------------------------+
|                                                                                   |
|  +--------------------+         One-Way Snapshot        +----------------------+  |
|  |    Main Window     | ------------------------------> |  AITrainingWindow    |  |
|  |  (LocalizationApp) |    (Anchors, Walls, Traj,       |  (Isolated Session)  |  |
|  +--------------------+     Channel, Energy Config)     +----------------------+  |
|                                                                    |              |
|                                            Instantiates Isolated   |              |
|                                                                    v              |
|                                                         +----------------------+  |
|                                                         |   TrainingWorker     |  |
|                                                         +----------------------+  |
|                                                                    |              |
|                                           Protocol v3 (TCP:5555)   |              |
|                                                                    v              |
|                                                         +----------------------+  |
|                                                         |    AIGymServer       |  |
|                                                         +----------------------+  |
|                                                                    ^              |
|                                            JSON Frames over TCP    |              |
|                                                                    v              |
|                                                         +----------------------+  |
|                                                         |  PulseDutyCycleEnv   |  |
|                                                         | (Gymnasium Wrapper)  |  |
|                                                         +----------------------+  |
|                                                                    ^              |
|                                            (obs, rew, done, act)   |              |
|                                                                    v              |
|                                                         +----------------------+  |
|                                                         |      RL Agent        |  |
|                                                         |  (PPO, SAC, DQN...)  |  |
|                                                         +----------------------+  |
+-----------------------------------------------------------------------------------+
```

1. **State Isolation:** The training environment receives a complete, immutable snapshot of the main application's environment state (`map_snapshot.py`), including floorplan polygons, anchor coordinates, custom trajectories, radio propagation parameters, and energy models.
2. **Execution Worker:** The snapshot seeds a dedicated `TrainingWorker` managing an isolated simulation engine (`AITrainingEngine`).
3. **Gym Server:** The worker runs a socket server (`AIGymServer`) exposing the simulation as an RL environment conforming to standard Gymnasium semantics.

### 3.2 Dual Operating Modes: Networked TCP vs. In-Process Engine
The environment class `PulseDutyCycleEnv` supports two operational modes controlled by the `mode` parameter:

#### A. Networked TCP Mode (`mode="tcp"`)
- The agent runs as an independent external process (or background subprocess spawned by `AITrainingWindow`) communicating with `AIGymServer` over a local loopback TCP socket (default: `127.0.0.1:5555`).
- Framing uses newline-delimited JSON (`\n`) adhering to **Protocol v3**.
- Features strict initial handshakes (`{"type": "hello", "protocol_version": 3}`) and bidirectional payload verification.
- **Primary Use Case:** Interactive training supervised via the GUI, external Python scripts, or distributed multi-process training harnesses.

#### B. In-Process Engine Mode (`mode="engine"`)
- The environment directly instantiates `AITrainingEngine` in the same Python process memory space, bypassing TCP socket serialization, network buffers, and JSON parsing.
- Achieves orders-of-magnitude faster execution ($> 1000\text{ steps/sec}$).
- **Primary Use Case:** Continuous Integration (CI) regression suites, headless batch training, and rapid hyperparameter grid searches.

### 3.3 The Core File Hierarchy and Subsystem Modules
The RL framework is partitioned into modular packages:

```
PULSE project/
├── pulse_rl/                               # Core Reinforcement Learning Package
│   ├── __init__.py                         # Package exports and registry setup
│   ├── env.py                              # PulseDutyCycleEnv (Gymnasium interface)
│   ├── features.py                         # ObservationExtractor & MacroWindowStats
│   ├── rewards.py                          # DutyCycleRewardCalculator & RewardWeights
│   ├── client.py                           # PulseTCPClient (Protocol v3 client)
│   ├── train.py                            # CLI & subprocess training entry point
│   └── agents/                             # Pluggable Agent Architecture Library
│       ├── __init__.py                     # Agent registry export
│       ├── base.py                         # BaseRLAgent abstract interface
│       ├── ppo_agent.py                    # Continuous & Discrete PPO
│       ├── sac_agent.py                    # Continuous Twin-Critic SAC
│       ├── dqn_agent.py                    # Discrete Dueling Double DQN
│       ├── baselines.py                    # Heuristic & Static Baselines
│       └── custom_template.py              # Recurrent GRU Actor-Critic template
├── src/
│   ├── api/
│   │   ├── ai_gym_server.py                # Protocol v3 TCP Server implementation
│   │   ├── ai_training_engine.py           # Multi-agent simulation physics & EKF runner
│   │   ├── ai_training_worker.py           # Background thread orchestrator
│   │   ├── ai_training_facade.py           # Public API facade for main application
│   │   └── map_snapshot.py                 # Deep serialization of environment state
│   ├── gui/windows/
│   │   └── ai_training_window.py           # Standalone GUI dashboard with live charts
│   └── user_algorithms/
│       └── duty_cycle_uwb_imu_na_aekf_2.py # Target duty-cycled localization filter
```

---

## 4. Training Environment and Problem Formulation (`PulseDutyCycleEnv`)

### 4.1 Two-Tier Temporal Hierarchy: Macro-Steps vs. Micro-Steps
A central design decision of the PULSE RL framework is the separation between simulation physics ticks (**Micro-Steps**) and reinforcement learning decisions (**Macro-Steps**).

```
Simulation Micro-Steps: dt = 0.005s (200 Hz)
+-------+-------+-------+-------+-------+ ... +-------+
| dt_1  | dt_2  | dt_3  | dt_4  | dt_5  |     | dt_K  |
+-------+-------+-------+-------+-------+ ... +-------+
\_____________________________________________________/
                           |
                           v
           One RL Macro-Step (Decision Horizon)
      Agent selects (DUTY_CYCLE_PERIOD, IMU_ONLY_PORCENTAGE)
```

- **Micro-Step ($\Delta t$):** The base simulation integration step (typically $\Delta t = 0.005\text{ s}$ or $200\text{ Hz}$). At every micro-step, the tag moves along its kinematic path, UWB channel fading and NLOS occlusions are computed, IMU accelerometers and gyroscopes synthesize noisy readings, and the Kalman filter performs prediction and/or correction steps.
- **Macro-Step ($T_{\text{macro}}$):** The temporal granularity at which the RL agent intervenes. Choosing duty-cycle parameters at $200\text{ Hz}$ would be physically nonsensical and computationally prohibitive, as a duty-cycle schedule requires several seconds to unfold. Therefore, each RL action is held constant across a horizon of $K$ micro-steps.

### 4.2 Dynamic Horizon: Fixed $K$ vs. Cycle-Synchronized $K$
The environment provides two distinct operational mechanisms for determining the horizon length $K$:

1. **Fixed Horizon Mode (`cycle_synced_k = False`):**
   The horizon is a static integer constant $K = \text{k\_steps}$ (default: $K = 200$, corresponding to $1.0\text{ s}$ at $\Delta t = 0.005\text{ s}$). The agent decides a new schedule every $1.0\text{ s}$, regardless of whether the internal filter has completed its cycle.
2. **Cycle-Synchronized Horizon Mode (`cycle_synced_k = True`):**
   The horizon dynamically adapts to the selected duty-cycle period:
   $$K = \operatorname{round}\left( \frac{T_{\text{cycle}}}{\Delta t} \right)$$
   Under this formulation, one macro-step spans exactly one complete physical duty-cycle execution (both the IMU-only phase and the hybrid fusion phase). This synchronizes reward feedback with complete cycle dynamics.

### 4.3 Episode Lifecycle, Boundary Conditions, and Termination Criteria
Each training episode consists of sequential macro-step decisions:
- **Initialization (`reset`):** Triggered at episode commencement. In TCP mode, the socket client dispatches `{"command": "reset", "protocol_version": 3}` to the worker. The worker resets the kinematic tag path, zeroes elapsed simulation clocks, clears historical filter trajectories, and resets cumulative energy counters. An initial warmup tick executes to produce the first state observation.
- **Step (`step`):** The agent submits an action. The environment decodes the parameters, commands the engine for $K$ ticks, accumulates telemetry statistics, aggregates window metrics, evaluates the reward function, and constructs the next state vector $s_{t+1}$.
- **Termination vs. Truncation:**
  - `terminated` is set to `False` by default (the localization filter does not fail catastrophically in a way that terminates the process).
  - `truncated` evaluates to `True` when the macro-step counter reaches `max_macro_steps`:
    $$\text{macro\_step\_count} \ge \text{max\_macro\_steps}$$
    (default: $30 - 50$ macro-steps per episode, representing $60\text{ s} - 300\text{ s}$ of continuous simulation).

### 4.4 Environmental Stochasticity and Partial Observability (POMDP)
While the tag trajectory can follow deterministic geometric paths (e.g., Circular, Figure-8, Square), the environment is strictly stochastic:
- **Radio Frequency Noise:** UWB distance measurements are perturbed by channel path-loss exponent attenuation, log-normal shadow fading, and measurement noise $\mathcal{N}(0, \sigma_{\text{uwb}}^2)$.
- **NLOS Obstacles:** When the line-of-sight vector intersects a wall or moving obstacle, the signal is corrupted by positive exponential biases.
- **Sensor Noise:** IMU accelerations and angular velocities are injected with white noise and stochastic drift biases.
- **Partial Observability:** The true physical state comprises exact continuous coordinates, unobservable sensor biases, and radio multipath geometry. The RL agent observes only a compact, filtered 16-dimensional telemetry vector. The task is therefore formally a **Partially Observable Markov Decision Process (POMDP)**.

---

## 5. State-Space Definition and Feature Engineering (`ObservationExtractor`)

The observation space is a continuous 16-dimensional vector bounded within $[-5.0, 5.0]^{16}$ and represented as `gymnasium.spaces.Box(low=-5.0, high=5.0, shape=(16,), dtype=np.float32)` in [`pulse_rl/features.py`](file:///c:/Users/tmoussa/Desktop/Irisa%20Job/PULSE%20project/pulse_rl/features.py).

### 5.1 The 16-Dimensional Observation Vector: Comprehensive Inventory

All arbitrary scaling fractions (such as `/2.0`, `/3.0`, `/5.0`) and instantaneous power terms have been removed so that each state feature directly reflects its physical telemetry value or $[0, 1]$ normalized ratio from `MacroWindowStats`:

| Index | Feature Parameter | `MacroWindowStats` Source | Mathematical Formulation | Nominal Range | Physical & Decision-Making Semantics |
|---|---|---|---|---|---|
| `[0]` | Dynamic Accel Excess | `acc_norm_mean` | $\bar{\|\mathbf{a}\|} - g_{\text{offset}}$ | $[-1.0, 5.0]$ | Mean dynamic linear acceleration excess ($\text{m/s}^2$). High excess implies aggressive maneuvers where IMU dead-reckoning rapidly drifts. |
| `[1]` | Accel Std / Motion Intensity | `acc_norm_std` | $\sigma_{\|\mathbf{a}\|}$ | $[0.0, 5.0]$ | Standard deviation of acceleration magnitude ($\text{m/s}^2$). High values indicate vibration, foot-strike impacts, or erratic motion. |
| `[2]` | Mean Turning Rate | `gyro_z_abs_mean`| $\overline{\|\omega_z\|}$ | $[0.0, 5.0]$ | Mean yaw angular velocity ($\text{rad/s}$). High rotational velocity induces rapid yaw drift in dead-reckoning and requires UWB stabilization. |
| `[3]` | Peak Turning Rate | `gyro_z_abs_max` | $\max \|\omega_z\|$ | $[0.0, 5.0]$ | Peak angular velocity ($\text{rad/s}$). Informs the agent of sudden directional turns within the macro-window. |
| `[4]` | Net Heading Rotation | `heading_change_rad` | $\frac{\|\Delta \psi\|}{\pi}$ | $[0.0, 1.0]$ | Net angular displacement wrapped in $[-\pi, \pi]$ and normalized by $\pi$. Detects sustained curvilinear motion. |
| `[5]` | ZUPT Stillness Ratio | `zupt_ratio` | $\frac{1}{K}\sum_{k=1}^K \mathbb{I}_{\text{ZUPT},k}$ | $[0.0, 1.0]$ | Fraction of ticks where Zero Velocity Update (ZUPT) detected stillness. High ZUPT enables maximum sleep ($\rho_{\text{imu}} \to 1.0$). |
| `[6]` | Latest Horizontal Accel | `latest_acc` | $\sqrt{a_{x,K}^2 + a_{y,K}^2}$ | $[0.0, 5.0]$ | Planar horizontal acceleration magnitude ($\text{m/s}^2$) at the end of the window. Captures instantaneous kinematic transitions. |
| `[7]` | Normalized Energy Saved | `normalized_energy_saved` | $\eta_{\text{energy}} = \operatorname{clip}\!\left(\frac{E_{\max} - E_{\text{agent}}}{E_{\max} - E_{\min}}, 0, 1\right)$ | $[0.0, 1.0]$ | Fraction of controllable UWB energy saved over the $K$-step window relative to $E_{\min}$ (IMU-only) and $E_{\max}$ (always-on UWB+IMU). |
| `[8]` | UWB Active Duty Ratio | `uwb_active_ratio` | $\frac{1}{K}\sum_{k=1}^K \mathbb{I}_{\text{UWB},k}$ | $[0.0, 1.0]$ | Fraction of ticks in the window where the UWB radio window was open (`uwb_window_open = True`). |
| `[9]` | Filter Uncertainty Metric | `pos_cov_trace` | $\ln(1 + \operatorname{tr}(\mathbf{P}_{\text{pos}}))$ | $[0.0, 5.0]$ | Log-compressed trace of the EKF positional covariance matrix $\mathbf{P}_{\text{pos}} = \sigma_x^2 + \sigma_y^2$. Quantifies filter self-uncertainty. |
| `[10]`| Time Since Last UWB | `time_since_uwb_s` | $\frac{t_{\text{since\_uwb}}}{T_{\text{max}}}$ | $[0.0, 2.0]$ | Elapsed duration since the last valid UWB range update normalized by $T_{\max}$. Escalates as dead-reckoning persists. |
| `[11]`| NLOS Channel Occlusion | `nlos_ratio` | $\frac{N_{\text{NLOS}}}{N_{\text{anchors}}}$ | $[0.0, 1.0]$ | Fraction of anchors currently occluded by obstacles (NLOS). Degrades UWB ranging quality. |
| `[12]`| Mean Localization Error | `mean_error_m` | $\bar{e}_t = \frac{1}{K}\sum_{k=1}^K e_k$ | $[0.0, 5.0]$ | Mean Euclidean ground-truth error ($\text{m}$). Zeroed if `include_gt_error=False`. Directly quantifies tracking accuracy. |
| `[13]`| Error Trend | `error_trend_m` | $e_K - e_1$ | $[-5.0, 5.0]$ | Net change in tracking error ($\text{m}$) across the window. Positive values indicate progressive filter divergence. |
| `[14]`| Current Period Encoding| `duty_cycle_period_s` | $\frac{T_{\text{cycle}} - T_{\text{min}}}{T_{\text{max}} - T_{\text{min}}}$ | $[0.0, 1.0]$ | Min-max normalized representation of the active $T_{\text{cycle}}$, providing state awareness of the current schedule. |
| `[15]`| Current IMU Ratio | `imu_only_percentage` | $\rho_{\text{imu}}$ | $[0.0, 1.0]$ | Active fraction of IMU-only dead-reckoning in the current schedule. |

### 5.2 Code Implementation & Mathematical Formulation (`pulse_rl/features.py`)

In `ObservationExtractor.summarize_window()` and `ObservationExtractor.to_feature_vector()`, the $K$ micro-step state dictionaries are aggregated and mapped directly into the 16-D vector:

```python
# pulse_rl/features.py: ObservationExtractor.to_feature_vector(stats)
g_offset = 9.81 if stats.acc_norm_mean > 5.0 else 0.0
acc_excess = stats.acc_norm_mean - g_offset
acc_std = stats.acc_norm_std
gyro_mean = stats.gyro_z_abs_mean
gyro_max = stats.gyro_z_abs_max
heading_norm = stats.heading_change_rad / math.pi

ax = stats.latest_acc[0] if len(stats.latest_acc) > 0 else 0.0
ay = stats.latest_acc[1] if len(stats.latest_acc) > 1 else 0.0
acc_xy_mag = math.hypot(ax, ay)

eta_energy = float(np.clip(stats.normalized_energy_saved, 0.0, 1.0))
cov_log = math.log1p(max(0.0, stats.pos_cov_trace))
t_uwb_norm = stats.time_since_uwb_s / max(self.period_max, 1.0)

err_m = stats.mean_error_m if self.include_gt_error else 0.0
trend_m = stats.error_trend_m if self.include_gt_error else 0.0
period_norm = (stats.duty_cycle_period_s - self.period_min) / (self.period_max - self.period_min)
```

1. **Gravity Offset Removal (`[0]`):** Identifies whether 3D accelerometer norms include gravity ($9.81\text{ m/s}^2$):
   $$g_{\text{offset}} = \begin{cases} 9.81 & \text{if } \bar{\|\mathbf{a}\|} > 5.0 \\ 0.0 & \text{otherwise} \end{cases}$$
2. **Heading Unwrapping (`[4]`):** Net yaw rotation over the $K$-step window wrapped to $[0, \pi]$ and normalized by $\pi$:
   $$\Delta \psi = \left| (\psi_K - \psi_1 + \pi) \pmod{2\pi} - \pi \right|, \qquad s_t[4] = \frac{\Delta \psi}{\pi} \in [0, 1]$$
3. **Window Energy & Normalized Energy Saved (`[7]`):**
   Over the $K$ micro-steps of the macro-window:
   - $E_{\text{agent}} = \sum_{k=1}^K E_{\text{step}, k}$ (`window_energy_agent_uJ`): Total energy (in $\mu\text{J}$) consumed by the tag under the agent's schedule.
   - $E_{\max} = E_{\text{ref, UWB}}$ (`window_energy_ref_uwb_uJ`): **Maximum reference energy** (in $\mu\text{J}$), representing the energy consumed when the UWB radio and IMU are kept **continuously active ($100\%$ UWB+IMU fusion, $\rho_{\text{imu}} = 0$)** across all $K$ ticks.
   - $E_{\min} = E_{\text{ref, IMU}}$ (`window_energy_ref_imu_uJ`): **Minimum reference energy** (in $\mu\text{J}$), representing the baseline energy consumed when the UWB radio is kept **permanently OFF in sleep mode ($100\%$ IMU-only dead-reckoning, $\rho_{\text{imu}} = 1$)** across all $K$ ticks.
   - Normalized energy saved $\eta_{\text{energy}} \in [0.0, 1.0]$:
     $$s_t[7] = \eta_{\text{energy}} = \operatorname{clip}\!\left(\frac{E_{\max} - E_{\text{agent}}}{\max(E_{\max} - E_{\min}, 10^{-6})},\; 0.0,\; 1.0\right)$$
4. **Filter Positional Uncertainty (`[9]`):** Extracted from the EKF state covariance matrix $\mathbf{P}_{\text{pos}}$:
   $$\operatorname{tr}(\mathbf{P}_{\text{pos}}) = P_{0,0} + P_{1,1} = \sigma_x^2 + \sigma_y^2, \qquad s_t[9] = \ln(1 + \max(0, \operatorname{tr}(\mathbf{P}_{\text{pos}})))$$

### 5.3 Bounding and Numerical Stability
To prevent extreme outliers (such as covariance divergence or NaN values) from destabilizing neural network updates, the 16-D vector is clipped to $[-5.0, 5.0]$:
$$\mathbf{s}_t = \operatorname{clip}\left( \operatorname{nan\_to\_num}(\mathbf{v}, \text{nan}=0.0, \text{posinf}=5.0, \text{neginf}=-5.0), -5.0, 5.0 \right)$$

### 5.4 State Representation Advantages, Limitations, and Observability Analysis
- **Advantages:** 
  - Combines physical motion dynamics (accel, gyro, ZUPT) with energy conservation ($\eta_{\text{energy}}$), filter self-confidence ($\ln(1 + \operatorname{tr}(\mathbf{P}_{\text{pos}}))$), and channel context (NLOS ratio).
  - Explicit schedule memory ($s_t[14], s_t[15]$) preserves Markovian structure across macro-steps.
- **Limitations:**
  - Features `[12]` and `[13]` rely on ground-truth simulation positions during training. For real-world deployment without ground truth, set `include_gt_error_in_obs=False` so the policy relies on filter covariance $s_t[9]$.

---

## 6. Action-Space Formulation and Decision-Making (`PulseDutyCycleEnv`)

### 6.1 The Physical Semantics of Actions
At each macro-step $t$, the agent selects a 2D action $a_t$ governing the duty-cycle schedule of `DutyCycleUwbImuFusionNaAekf2Algorithm` for the upcoming $K$ micro-steps:
$$a_t = \begin{bmatrix} T_{\text{cycle}} \\ \rho_{\text{imu}} \end{bmatrix} \in \mathcal{A}$$

1. **`duty_cycle_period` ($T_{\text{cycle}} \in [T_{\min}, T_{\max}] = [0.5\text{ s}, 12.0\text{ s}]$):** Total duration in seconds of one complete duty cycle.
2. **`imu_only_percentage` ($\rho_{\text{imu}} \in [0.0, 1.0]$):** Fraction of $T_{\text{cycle}}$ allocated exclusively to IMU-only dead-reckoning (with UWB radio OFF).

Within each cycle of length $T_{\text{cycle}}$, the filter splits execution into two windows:
$$T_{\text{imu}} = T_{\text{cycle}} \cdot \rho_{\text{imu}} \quad \text{(UWB OFF: pure IMU dead-reckoning, consumes } E_{\min}\text{)}$$
$$T_{\text{hybrid}} = T_{\text{cycle}} \cdot (1.0 - \rho_{\text{imu}}) \quad \text{(UWB ON: full NA-AEKF fusion, consumes } E_{\max}\text{)}$$

```
|<----------------------- DUTY_CYCLE_PERIOD (T_cycle) ----------------------->|
|                                            |                                |
|<-------- IMU_ONLY_DURATION (T_imu) ------->|<---- HYBRID_DURATION (T_uwb) ->|
|  UWB Radio: OFF (Sleep Mode, E_min)        |  UWB Radio: ON (Active TWR)    |
|  Filter: Pure IMU Dead-Reckoning           |  Filter: Full NA-AEKF Fusion   |
```

### 6.2 Mathematical Formulation of the Action Function in the Continuous Environment

In the continuous control regime ($\mathcal{A}_{\text{cont}} = [T_{\min}, T_{\max}] \times [0.0, 1.0] = [0.5\text{ s}, 12.0\text{ s}] \times [0.0, 1.0] \subset \mathbb{R}^2$), the RL agent (such as `SACAgent`, `PPOAgent`, or `RecurrentGRUAgent`) computes and executes the physical action vector $\mathbf{a}_t = [T_{\text{cycle}},\, \rho_{\text{imu}}]^T$ from the 16-dimensional observation state $\mathbf{s}_t \in [-5.0, 5.0]^{16}$ through the following five-stage mathematical pipeline:

#### 1. Latent Feature Extraction
Given the current state vector $\mathbf{s}_t \in \mathbb{R}^{16}$, the Actor neural network backbone $f_\theta$ computes a latent representation $\mathbf{h}_t$:
$$\mathbf{h}_t = f_\theta(\mathbf{s}_t) \in \mathbb{R}^{d_h} \quad (d_h = 128 \text{ for SAC/PPO},\; d_h = 64 \text{ for RecurrentGRU})$$

#### 2. Gaussian Policy Parameterization
From $\mathbf{h}_t$, two linear projection heads parameterize a 2D diagonal Gaussian distribution over the unconstrained pre-activation space $\mathbb{R}^2$:
$$\boldsymbol{\mu}_t = \begin{bmatrix} \mu_0(\mathbf{s}_t) \\ \mu_1(\mathbf{s}_t) \end{bmatrix} = \mathbf{W}_\mu \mathbf{h}_t + \mathbf{b}_\mu \in \mathbb{R}^2$$
$$\log \boldsymbol{\sigma}_t = \operatorname{clip}\!\left(\mathbf{W}_\sigma \mathbf{h}_t + \mathbf{b}_\sigma,\; \ell_{\min},\; \ell_{\max}\right), \qquad \boldsymbol{\sigma}_t = \begin{bmatrix} \sigma_0(\mathbf{s}_t) \\ \sigma_1(\mathbf{s}_t) \end{bmatrix} = \exp(\log \boldsymbol{\sigma}_t) \in \mathbb{R}_+^2$$
*(In `PPOAgent` and `RecurrentGRUAgent`, $\log \boldsymbol{\sigma}$ is a learnable parameter vector $\boldsymbol{\theta}_\sigma \in \mathbb{R}^2$ clamped to $[-1.6, 1.0]$ or $[-3.0, 1.0]$; in `SACAgent`, it is state-dependent and clamped to $[-5.0, 1.5]$).*

#### 3. Unconstrained Action Sampling (Stochastic Training vs. Deterministic Evaluation)
An unconstrained pre-squashed vector $\mathbf{u}_t = [u_0, u_1]^T \in \mathbb{R}^2$ is obtained via the reparameterization trick during training or by taking the exact distribution mean during deterministic evaluation:
$$\mathbf{u}_t = \begin{bmatrix} u_0 \\ u_1 \end{bmatrix} = \begin{cases} \boldsymbol{\mu}_t + \boldsymbol{\sigma}_t \odot \boldsymbol{\epsilon}_t, \quad \boldsymbol{\epsilon}_t \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_2) & \text{(Stochastic Exploration / Training)} \\[6pt] \boldsymbol{\mu}_t & \text{(Deterministic Evaluation)} \end{cases}$$

#### 4. Hyperbolic Tangent ($\tanh$) Squashing & Log-Probability Correction
To bound the continuous action smoothly without gradient truncation, $\mathbf{u}_t$ is squashed through an element-wise hyperbolic tangent function into the normalized hypercube $[-1.0, 1.0]^2$:
$$\tilde{\mathbf{a}}_t = \begin{bmatrix} \tilde{a}_0 \\ \tilde{a}_1 \end{bmatrix} = \tanh(\mathbf{u}_t) = \begin{bmatrix} \dfrac{e^{u_0} - e^{-u_0}}{e^{u_0} + e^{-u_0}} \\[8pt] \dfrac{e^{u_1} - e^{-u_1}}{e^{u_1} + e^{-u_1}} \end{bmatrix} \in [-1.0, 1.0]^2$$
By the change-of-variables theorem, the exact log-likelihood of selecting the squashed action $\tilde{\mathbf{a}}_t$ is:
$$\ln \pi_\theta(\tilde{\mathbf{a}}_t \mid \mathbf{s}_t) = \sum_{i=0}^{1} \left( \ln \mathcal{N}\!\left(u_i;\, \mu_i, \sigma_i^2\right) - \ln\!\left(1 - \tanh^2(u_i) + 10^{-6}\right) \right)$$

#### 5. Affine Transformation to Physical Schedule Bounds (`_to_physical_act` / `_scale_squashed_to_bounds`)
First, each squashed component $\tilde{a}_i \in [-1.0, 1.0]$ is shifted and scaled to the unit interval $[0.0, 1.0]$:
$$p_{\text{norm}} = 0.5 \cdot (\tilde{a}_0 + 1.0) \in [0.0, 1.0], \qquad \rho_{\text{norm}} = 0.5 \cdot (\tilde{a}_1 + 1.0) \in [0.0, 1.0]$$
Next, $p_{\text{norm}}$ and $\rho_{\text{norm}}$ are mapped to the physical duty-cycle parameters $(T_{\text{cycle}}, \rho_{\text{imu}})$ and enforced by `PulseDutyCycleEnv.decode_action()`:
$$T_{\text{cycle}} = \operatorname{clip}\!\Big(T_{\min} + p_{\text{norm}} \cdot (T_{\max} - T_{\min}),\; T_{\min},\; T_{\max}\Big) = T_{\min} + 0.5 \cdot (\tilde{a}_0 + 1.0) \cdot (T_{\max} - T_{\min})$$
$$\rho_{\text{imu}} = \operatorname{clip}\!\Big(\rho_{\text{norm}},\; 0.0,\; 1.0\Big) = \operatorname{clip}\!\Big(0.5 \cdot (\tilde{a}_1 + 1.0),\; 0.0,\; 1.0\Big)$$

Conversely, when storing transitions in off-policy replay buffers (`SACAgent._to_normalized_act`), the inverse mapping from physical parameters $[T_{\text{cycle}}, \rho_{\text{imu}}]$ back to $[-1.0, 1.0]^2$ is computed as:
$$\tilde{a}_0 = \operatorname{clip}\!\left(2.0 \cdot \frac{T_{\text{cycle}} - T_{\min}}{T_{\max} - T_{\min}} - 1.0,\; -1.0,\; 1.0\right), \qquad \tilde{a}_1 = \operatorname{clip}\!\left(2.0 \cdot \rho_{\text{imu}} - 1.0,\; -1.0,\; 1.0\right)$$

*(Note: When operating in discrete mode `action_mode="discrete"` over the $M = 6 \times 5 = 30$ Cartesian grid $\mathcal{A}_{\text{disc}} = \mathcal{T}_{\text{grid}} \times \mathcal{R}_{\text{grid}}$, the agent selects an integer index $k_t \in \{0, \dots, 29\}$ via $k_t = \arg\max_k Q_\theta(\mathbf{s}_t, k)$ in `DoubleDQN` or $k_t \sim \operatorname{Categorical}(\operatorname{softmax}(\mathbf{z}_t))$ in `PPO Discrete`, which decodes via Euclidean integer division as $T_{\text{cycle}} = \mathcal{T}_{\text{grid}}[\lfloor k_t / 5 \rfloor]$ and $\rho_{\text{imu}} = \mathcal{R}_{\text{grid}}[k_t \bmod 5]$).*

### 6.3 Action Decision & Filter Execution Mechanism
When the agent submits action $a_t$ to `PulseDutyCycleEnv.step(action)`:

```
                                    Tick dt (5 ms)
                                       |
                                       v
                    +------------------------------------+
                    | Local Duty-Cycle Clock:            |
                    | cycle_phase_time = (t mod T_cycle) |
                    +------------------------------------+
                                       |
                      +----------------+----------------+
                      |                                 |
                      v                                 v
        cycle_phase_time < T_imu          cycle_phase_time >= T_imu
                      |                                 |
                      v                                 v
        +---------------------------+     +---------------------------+
        |     IMU-Only Phase        |     |       Fusion Phase        |
        |     (Dead Reckoning)      |     |         (NA-AEKF)         |
        +---------------------------+     +---------------------------+
        | • UWB Radio: OFF (Sleep)  |     | • UWB Radio: ON (Active)  |
        | • Energy: E_min           |     | • Energy: E_max           |
        | • Predict: IMU Speed DR   |     | • Predict: EKF Kinematics |
        | • Correction: None        |     | • Correction: UWB Ranges  |
        | • P_pos Covariance Grows  |     | • P_pos Covariance Shrinks|
        +---------------------------+     +---------------------------+
```

1. **Action Decoding (`decode_action`):** `PulseDutyCycleEnv` converts the agent's action into $(T_{\text{cycle}}, \rho_{\text{imu}})$ and determines the macro-step horizon $K$ (`k_steps` in fixed mode, or $\operatorname{round}(T_{\text{cycle}} / \Delta t)$ when `cycle_synced_k=True`).
2. **Local Phase Timing:** Across each of the $K$ micro-steps, the filter tracks its local phase clock $\tau_{\text{phase}} \in [0, T_{\text{cycle}})$. If $\tau_{\text{phase}} < T_{\text{imu}}$, the tick executes in **IMU-Only Mode**; otherwise, it executes in **Hybrid Fusion Mode**.
3. **Phase Transition (Fusion $\to$ IMU-Only):**
   The filter freezes and caches the EKF state vector $\hat{\mathbf{x}}_{\text{ekf}}$ and covariance matrix $\mathbf{P}$, deactivates the UWB radio (`uwb_window_open = False`), and propagates position using IMU dead-reckoning (`ImuspeeddeadreckoningalgorithmAlgorithm`).
4. **Phase Transition (IMU-Only $\to$ Fusion):**
   Upon reaching $\tau_{\text{phase}} \ge T_{\text{imu}}$, the UWB radio wakes up (`uwb_window_open = True`), the dead-reckoned position is transferred back into the EKF state vector, and the positional covariance is inflated ($\mathbf{P}_{\text{pos}} \leftarrow \mathbf{P}_{\text{pos}} \times \kappa_{\text{inflate}}$, $\kappa_{\text{inflate}} = 5.0$) so the Kalman gain $\mathbf{K} = \mathbf{P} \mathbf{H}^T (\mathbf{H} \mathbf{P} \mathbf{H}^T + \mathbf{R})^{-1}$ rapidly corrects accumulated dead-reckoning drift using fresh UWB ranges.
5. **Macro-Window Aggregation:** After $K$ micro-steps complete, `ObservationExtractor.extract()` summarizes the $K$ states into the next 16-D observation $\mathbf{s}_{t+1}$ and `MacroWindowStats`, and `DutyCycleRewardCalculator.compute()` returns the scalar reward $R_t$.

### 6.4 The Sequential Decision-Making Cycle
The complete execution sequence across a single macro-step unfolds through the following stages:

```
Agent                  PulseDutyCycleEnv         TrainingWorker/Engine         NA-AEKF v2 Filter
  |                            |                            |                          |
  |--- Select Action a_t ----->|                            |                          |
  |    [T_cycle, rho_imu]      |                            |                          |
  |                            |--- submit_action() ------->|                          |
  |                            |    for k in 1..K ticks:    |                          |
  |                            |                            |--- update(dt) ---------->|
  |                            |                            |    Evaluate phase clock  |
  |                            |                            |    Execute DR or Fusion  |
  |                            |                            |<-- (Estimate, Cov, E_k)--|
  |                            |<-- Collect State Dicts ----|                          |
  |                            |                            |                          |
  |                            | Summarize Window (Stats)   |                          |
  |                            | Compute eta_energy & R_t   |                          |
  |                            | Construct Next Obs s_{t+1} |                          |
  |<-- (s_{t+1}, R_t, done) ---|                            |                          |
  |                            |                            |                          |
  |--- Observe & Update ------>|                            |                          |
```

---

## 7. Multi-Objective Reward Engineering (`DutyCycleRewardCalculator`)

The reward function mathematically encodes the dual objectives of localization precision and energy efficiency. It is computed in `pulse_rl/rewards.py` at the conclusion of each macro-step. The framework supports **four selectable reward formulations**, configurable via `--reward-type` in the CLI or through the **Reward Formulation** dropdown in the GUI controller panel.

### 7.1 Selectable Formulations Overview

```
                                  +---------------------------------------+
                                  |       Selectable Reward Models        |
                                  +---------------------------------------+
                                                      |
         +----------------------------+---------------+---------------+----------------------------+
         |                            |                               |                            |
         v                            v                               v                            v
[v4: Dynamic Adaptive]    [v3: Gated Multiplicative]     [v2: Normalized Additive]    [v1: Linear Legacy]
 - Sliding window anti-    - Nonlinear accuracy gate      - Additive [0, 1] terms      - Linear error penalty
   stagnation penalty      - Multiplicative gate          - Quadratic target barrier   - Power ratio penalty
 - Kinematic target          coupling                     - Smoothness regularizer     - Discrete target bonus
   guidance (ZUPT/turns)   - ZUPT/turn risk shaping                                    - Smoothness regularizer
 - 0 smoothness penalty    - Smoothness regularizer
 - Tanh bounded barrier    - Soft-plus quadratic barrier
 (Recommended / Default)
```

---

### 7.2 Version 4: Dynamic Context-Tracking + Anti-Stagnation (`v4_dynamic_adaptive` — Recommended / Default)

Designed specifically to eliminate **Static Policy Collapse** (where an agent freezes onto a single safe-average action like $\rho_{\text{imu}} \approx 0.55, T \approx 4.5\text{ s}$ to dodge smoothness penalties).

#### Mathematical Formulation
$$R_t = R_{\text{performance}} + R_{\text{context}} + R_{\text{stagnation}} + R_{\text{violation}}$$

#### 1. Performance Gate (Multiplicative Coupling)
$$R_{\text{perf}} = 0.30 \cdot \text{gate}_{\text{acc}} + w_{\text{energy}} \cdot \left(\eta_{\text{energy}}^{1.3}\right) \cdot \text{gate}_{\text{acc}}$$
$$\text{gate}_{\text{acc}} = \max\left(0.0, 1.0 - e_{\text{comp}}^2\right), \quad e_{\text{comp}} = w_{\text{mae}} \frac{\bar{e}}{e_{\text{ref}}} + w_{\text{rmse}} \frac{\text{RMSE}}{e_{\text{ref}}}$$

#### 2. Sliding Window Anti-Stagnation Penalty ($R_{\text{stagnation}}$)
Maintains a sliding history window $\mathcal{H}_W$ of the last $W = 6$ actions $(T_{\text{norm}}, \rho_{\text{imu}})$. When $|\mathcal{H}_W| \ge 4$:
$$\sigma_{\text{act}} = \frac{1}{2}\left(\text{std}(T_{\text{norm}}) + \text{std}(\rho_{\text{imu}})\right)$$
If $\sigma_{\text{act}} < \sigma_{\min} = 0.045$:
$$R_{\text{stagnation}} = -w_{\text{stagnation}} \cdot \mu_{\text{middle}} \cdot \left(1.0 - \frac{\sigma_{\text{act}}}{\sigma_{\min}}\right)^2, \quad (w_{\text{stagnation}} = 0.75)$$
where $\mu_{\text{middle}} = 1.5$ if the mean IMU percentage sits in the lazy middle zone $[0.35, 0.68]$, else $1.0$.

#### 3. High-IMU Duty Incentive & Low-IMU Penalty ($\rho_{\text{imu}} \ge 0.50$)
To ensure the policy favors high energy conservation and actively operates in high-sleep duty cycles:
$$R_{\text{imu\_push}} = \begin{cases} +w_{\text{high\_imu}} \cdot (\rho_{\text{imu}} - 0.50) \cdot \text{gate}_{\text{acc}}, & \text{if } \rho_{\text{imu}} \ge 0.50 \\ -w_{\text{low\_imu}} \cdot (0.50 - \rho_{\text{imu}}), & \text{if } \rho_{\text{imu}} < 0.50 \end{cases}$$
- **When $\rho_{\text{imu}} \ge 0.50$:** Positive incentive ($w_{\text{high\_imu}} = 0.60$) reward is granted proportional to the sleep fraction, gated by tracking accuracy ($\text{gate}_{\text{acc}}$).
- **When $\rho_{\text{imu}} < 0.50$:** The agent receives a direct linear penalty ($w_{\text{low\_imu}} = 0.80$) for wasting UWB transceiver power.

#### 4. History Window Low-IMU Habit Penalty ($R_{\text{hist\_low\_imu}}$)
If the mean IMU percentage across the 6-step sliding history window $\bar{\rho}_{\text{window}} = \frac{1}{|\mathcal{H}_W|} \sum_{i} \rho_{\text{imu}, i}$ falls below $0.50$:
$$R_{\text{hist\_low\_imu}} = -w_{\text{hist\_low}} \cdot (0.50 - \bar{\rho}_{\text{window}}), \quad (w_{\text{hist\_low}} = 0.70)$$
Furthermore, if the agent freezes while maintaining a low IMU percentage ($\bar{\rho}_{\text{window}} < 0.55$), the anti-stagnation multiplier increases to $\mu = 2.0\times$, heavily punishing lazy low-sleep policies.

#### 5. Bidirectional Kinematic Target Guidance ($R_{\text{context}}$)
$$I_{\text{kin}} = \text{clip}\left(\left(0.65 \cdot \min(\text{gyro\_z\_norm}, 1.5) + 0.35 \cdot \min\left(\frac{\sigma_{\text{acc}}}{3.0}, 1.5\right)\right) \cdot (1.0 - \text{zupt\_ratio}), \; 0.0, \; 1.0\right)$$
$$\rho^*_{\text{target}} = \text{imu\_target\_floor} + (0.95 - \text{imu\_target\_floor}) \cdot (1.0 - I_{\text{kin}}), \quad (\text{imu\_target\_floor} = 0.50)$$
$$T^*_{\text{norm}} = 0.75 \cdot (1.0 - 0.85 \cdot I_{\text{kin}})$$
$$R_{\text{align}} = 0.35 \cdot \text{gate}_{\text{acc}} \cdot \left(1.0 - 0.6 \cdot |\rho_{\text{imu}} - \rho^*_{\text{target}}| - 0.4 \cdot |T_{\text{norm}} - T^*_{\text{norm}}|\right)$$
$$R_{\text{zupt\_waste}} = -0.45 \cdot \text{zupt\_ratio} \cdot (1.0 - \rho_{\text{imu}})$$
$$R_{\text{turn\_risk}} = -0.40 \cdot \min(\text{gyro\_z\_norm}, 1.5) \cdot \left(\rho_{\text{imu}}^2 + 0.5 \cdot T_{\text{norm}}^2\right)$$
$$R_{\text{context}} = R_{\text{align}} + R_{\text{zupt\_waste}} + R_{\text{turn\_risk}}$$

#### 6. Smoothness Penalty Deletion
$$R_{\text{smooth}} = 0.0$$
Completely eliminates the action drag penalty, leaving the agent free to switch immediately between high-sleep and fusion states.

#### 7. Bounded Target Violation Penalty
$$R_{\text{violation}} = -2.5 \cdot \tanh\left(\max(0.0, e_{\text{comp}} - 1.0)\right)$$

#### Total v4 Reward:
$$R_t = R_{\text{perf}} + R_{\text{context}} + R_{\text{imu\_push}} + R_{\text{stagnation}} + R_{\text{hist\_low\_imu}} + R_{\text{violation}}$$

---

### 7.3 Version 3: Gated Multiplicative + Context-Alignment Shaping (`v3_gated_context`)

#### Mathematical Formulation
$$R_t = R_{\text{performance}} + R_{\text{context}} + R_{\text{violation}} + R_{\text{smooth}}$$

$$R_{\text{perf}} = 0.3 \cdot \text{gate}_{\text{acc}} + w_{\text{energy}} \cdot \left(\eta_{\text{energy}}^{1.2}\right) \cdot \text{gate}_{\text{acc}}$$

$$\text{gate}_{\text{acc}} = \max\left(0.0, 1.0 - e_{\text{comp}}^2\right) \in [0.0, 1.0]$$

$$e_{\text{comp}} = w_{\text{mae}} \cdot \left(\frac{\bar{e}}{e_{\text{ref}}}\right) + w_{\text{rmse}} \cdot \left(\frac{\text{RMSE}}{e_{\text{ref}}}\right)$$

$$\eta_{\text{energy}} = \text{clip}\left(\frac{E_{\max} - E}{\max(E_{\max} - E_{\min}, 10^{-6})}, 0.0, 1.0\right)$$

#### Context-Alignment Shaping ($R_{\text{context}}$)
$$R_{\text{context}} = R_{\text{zupt\_waste}} + R_{\text{turn\_risk}}$$
$$R_{\text{zupt\_waste}} = -w_{\text{zupt}} \cdot \text{zupt\_ratio} \cdot (1.0 - \rho_{\text{imu}}), \quad (w_{\text{zupt}} = 0.4)$$
$$R_{\text{turn\_risk}} = -w_{\text{turn}} \cdot \min(\text{gyro\_z\_norm}, 1.5) \cdot \rho_{\text{imu}}^2, \quad (w_{\text{turn}} = 0.3)$$

- **Stillness (ZUPT) Waste Penalty:** If the tag is stationary ($\text{zupt\_ratio} \to 1.0$), leaving the UWB radio awake ($\rho_{\text{imu}} < 1.0$) needlessly expends power with zero dynamics benefit, incurring a direct penalty.
- **Dynamic Turn Risk Penalty:** If the tag is undergoing high angular rates ($\min(\text{gyro\_z\_norm}, 1.5) > 0$), sleeping in pure IMU dead-reckoning ($\rho_{\text{imu}}^2 \to 1.0$) creates rapid heading drift integration, incurring a proactive risk penalty.

#### Soft-Plus Quadratic Barrier ($R_{\text{violation}}$)
$$\text{excess} = \max(0.0, e_{\text{comp}} - 1.0)$$
$$R_{\text{violation}} = -w_{\text{viol}} \cdot \left(\text{excess} + \text{excess}^2\right), \quad (w_{\text{viol}} = 4.0)$$

#### Action Smoothness Regularization ($R_{\text{smooth}}$)
$$R_{\text{smooth}} = -w_{\text{smooth}} \cdot \left[ \left(\frac{\Delta T_{\text{cycle}}}{T_{\max}}\right)^2 + (\Delta \rho_{\text{imu}})^2 \right], \quad (w_{\text{smooth}} = 0.10)$$

---

### 7.3 Version 2: Normalized Additive Balanced (`v2_normalized_additive`)
$$R_t = w_{\text{energy}} \cdot \eta_{\text{energy}} + w_{\text{acc}} \cdot \max(0, 1.0 - e_{\text{comp}}) - w_{\text{viol}} \cdot \left[\max(0, e_{\text{comp}} - 1.0)\right]^2 + R_{\text{smooth}}$$

---

### 7.4 Version 1: Linear Penalized Legacy (`v1_linear_legacy`)
$$R_t = -w_{\text{acc}} \cdot \bar{e} - w_{\text{energy}} \cdot \left(\frac{E_{\text{agent}}}{E_{\max}}\right) - w_{\text{viol}} \cdot \left[\max(0, \bar{e} - e_{\text{ref}})\right]^2 + \delta_{\text{bonus}} \cdot \mathbb{I}(\bar{e} \le e_{\text{ref}}) + R_{\text{smooth}}$$

### 7.5 Reference Energy Baselines: Maximum Energy ($E_{\max}$) vs. Minimum Energy ($E_{\min}$)
To provide mathematically consistent energy normalization across varying window lengths $K$ and anchor deployments, `ObservationExtractor` integrates two parallel reference energy baselines over the $K$ micro-steps of each macro-window:

1. **Maximum Reference Energy ($E_{\max} = E_{\text{ref, UWB}}$ / `window_energy_ref_uwb_uJ`):**
   Represents the upper energy bound (in $\mu\text{J}$) consumed when both the UWB transceiver and the IMU are kept **continuously active ($100\%$ UWB+IMU fusion, $\rho_{\text{imu}} = 0.0$)** across all $K$ micro-steps.
2. **Minimum Reference Energy ($E_{\min} = E_{\text{ref, IMU}}$ / `window_energy_ref_imu_uJ`):**
   Represents the lower physical energy bound (in $\mu\text{J}$) consumed when the UWB transceiver remains **permanently OFF in sleep mode ($100\%$ IMU-only dead-reckoning, $\rho_{\text{imu}} = 1.0$)** while only the IMU is active across all $K$ micro-steps.

The normalized energy saved $\eta_{\text{energy}} \in [0.0, 1.0]$ and percentage of energy saved are computed directly from these integrated window energies:
$$\eta_{\text{energy}} = \operatorname{clip}\!\left(\frac{E_{\max} - E_{\text{agent}}}{\max(E_{\max} - E_{\min}, 10^{-6})},\; 0.0,\; 1.0\right)$$
$$\text{Energy Saved } (\%) = \max\left(0, \left(1.0 - \frac{E_{\text{agent}}}{E_{\max}}\right) \times 100\right)$$

### 7.4 Hyperparameter Sensitivity, Reward Hacking Risks, and Pareto Balancing
The relative balance of $\alpha, \beta, \gamma_{\text{viol}},$ and $\delta_{\text{bonus}}$ governs the learned policy:
- **Risk of Pure Accuracy Policy ($\alpha \gg \beta$):** The agent converges to $\rho_{\text{imu}} = 0.0$ (continuous fusion), maximizing localization accuracy at the expense of energy efficiency.
- **Risk of Reward Hacking via Sleep Cycling ($\beta \gg \alpha$):** The agent discovers that dead-reckoning draws only $19.8\text{ mW}$ compared to $150\text{ mW}$, setting $\rho_{\text{imu}} \to 1.0$. The filter diverges, but cumulative energy penalties remain minimal.
- **Role of the Quadratic Barrier ($\gamma_{\text{viol}}$):** The barrier penalty $\gamma_{\text{viol}} = 3.0$ prevents this failure mode by imposing super-linear penalties once drift exceeds $e_{\text{target}}$, forcing the agent to reactivate UWB before divergence occurs.

---

## 8. Comprehensive Hyperparameter and Configuration Inventory

### 8.1 Environmental and Temporal Parameters

| Parameter Name | Default Value | Data Type | Source Location | Mathematical Role | Increasing Effect | Decreasing Effect | Dependency / Interaction |
|---|---|---|---|---|---|---|---|
| `dt` | `0.005` | `float` | `env.py`, `engine.py` | Micro-step step size $\Delta t$ (s) | Coarser integration; lower CPU load | Higher fidelity; increases tick count per macro-step | Governs EKF integration stability |
| `k_steps` | `200` | `int` | `env.py`, `train.py` | Static macro-step horizon $K$ | Slower agent reactions; smoother window averaging | More frequent agent updates; higher control overhead | Inactive when `cycle_synced_k=True` |
| `cycle_synced_k` | `False` | `bool` | `env.py`, `train.py` | Flag for dynamic $K = \text{round}(T_{\text{cycle}}/\Delta t)$ | Synchronizes decisions to full duty-cycle periods | Fixed-time decisions irrespective of cycle duration | Couples action $T_{\text{cycle}}$ to step count |
| `max_macro_steps`| `50` | `int` | `env.py`, `train.py` | Episode length limit | Longer training episodes; deeper trajectory exploration | Shorter episodes; more frequent resets | Directly sets episode truncation horizon |
| `period_min` | `0.5` | `float` | `env.py`, `train.py` | Lower bound $T_{\text{min}}$ (s) | Restricts high-frequency scheduling | Allows rapid duty-cycling down to sub-second periods | Lower bound of action clipping |
| `period_max` | `12.0` | `float` | `env.py`, `train.py` | Upper bound $T_{\text{max}}$ (s) | Allows prolonged dead-reckoning intervals | Caps duty-cycle length; enforces frequent fusion | Upper bound of action clipping |

### 8.2 Reward Formulation Weights

| Parameter Name | Default Value | Data Type | Source Location | Mathematical Role | Increasing Effect | Decreasing Effect | Dependency / Interaction |
|---|---|---|---|---|---|---|---|
| `w_energy` | `1.0` | `float` | `rewards.py` | Weight $w_{\text{energy}}$ on normalized energy savings $\eta_{\text{energy}} \in [0, 1]$ | Prioritizes radio sleep / battery extension | Less incentive for energy conservation | Balances against `w_accuracy` (aliased to `beta_energy`) |
| `w_accuracy` | `1.0` | `float` | `rewards.py` | Weight $w_{\text{accuracy}}$ on tracking score $\max(0, 1 - e_{\text{comp}}) \in [0, 1]$ | Emphasizes tracking accuracy within reference threshold | Permits looser tracking tolerance to save power | Balances against `w_energy` (aliased to `alpha_error`) |
| `w_mae` | `0.5` | `float` | `rewards.py` | Weight $w_{\text{mae}}$ on normalized mean absolute error $\bar{e} / e_{\text{ref}}$ | Penalizes sustained average displacement error | Shifts emphasis to peak/transient deviations | Constrained with $w_{\text{rmse}}$ ($w_{\text{mae}} + w_{\text{rmse}} = 1.0$) |
| `w_rmse` | `0.5` | `float` | `rewards.py` | Weight $w_{\text{rmse}}$ on normalized root-mean-square error $\text{RMSE} / e_{\text{ref}}$ | Strongly penalizes large drift spikes and transient divergence | Tolerates occasional bursts of drift | Constrained with $w_{\text{mae}}$ ($w_{\text{mae}} + w_{\text{rmse}} = 1.0$) |
| `w_violation` | `4.0` | `float` | `rewards.py` | Quadratic barrier weight $w_{\text{viol}}$ | Severely penalizes error exceeding reference threshold | Softens barrier boundary around $e_{\text{ref}}$ | Active only when $e_{\text{comp}} > 1.0$ (aliased to `gamma_violation`) |
| `error_ref_m` | `0.35` | `float` | `rewards.py` | Reference tracking threshold $e_{\text{ref}}$ (meters) | Expands acceptable drift zone; enables longer sleeping | Demands strict sub-decimetric tracking accuracy | Normalizes MAE and RMSE; sets violation threshold (aliased to `error_target_m`) |
| `w_smoothness` | `0.10` | `float` | `rewards.py` | Action regularization weight $w_{\text{smooth}}$ | Penalizes schedule adjustments across macro-steps | Permits rapid switching between consecutive steps | Penalizes $\Delta T_{\text{cycle}}$ and $\Delta \rho_{\text{imu}}$ (aliased to `delta_smoothness`) |

### 8.3 Learning and Optimization Hyperparameters Across Algorithms

| Parameter Name | Default Value | Applicable Agents | Source Location | Mathematical Role | Practical Behavioral Consequence |
|---|---|---|---|---|---|
| `lr` | `3e-4` (`5e-4` DQN)| All Learning Agents | `ppo_agent.py`, `sac_agent.py`, `dqn_agent.py` | Optimizer learning rate $\eta$ | High $\eta$ causes policy instability; low $\eta$ slows convergence |
| `gamma` | `0.98` | PPO, SAC, DQN, GRU | Agent `__init__` | Temporal discount factor $\gamma$ | Evaluates returns over horizons of $\approx \frac{1}{1 - \gamma} = 50$ macro-steps |
| `gae_lambda` | `0.95` | PPO | `ppo_agent.py` | GAE bias-variance trade-off $\lambda$ | Blends 1-step TD residuals with Monte Carlo returns |
| `clip_eps` | `0.2` | PPO | `ppo_agent.py` | PPO policy clip ratio $\epsilon$ | Constrains probability ratios $r_t(\theta) \in [1-\epsilon, 1+\epsilon]$ |
| `tau` | `0.01` (`0.02` DQN)| SAC, DoubleDQN | `sac_agent.py`, `dqn_agent.py` | Polyak target update coefficient $\tau$ | Slowly updates target networks: $\theta_{\text{target}} \leftarrow \tau \theta + (1-\tau)\theta_{\text{target}}$ |
| `target_entropy`| `-2.0` | SAC | `sac_agent.py` | Target entropy $\mathcal{H}_0$ | Sets minimum action stochasticity; drives auto-temperature $\alpha$ |
| `eps_start` | `1.0` | DoubleDQN | `dqn_agent.py` | Initial exploration rate $\epsilon_{\text{start}}$ | Pure random exploration at the start of training |
| `eps_end` | `0.05` | DoubleDQN | `dqn_agent.py` | Terminal exploration rate $\epsilon_{\text{end}}$ | Retains $5\%$ exploratory actions after decay |
| `eps_decay_steps`| `500` | DoubleDQN | `dqn_agent.py` | Linear decay horizon (steps) | Decays exploration over initial 500 macro-steps |

---

## 9. Implemented RL Philosophies and Model Zoo

The framework provides an extensible model library through the `@register_agent` decorator pattern.

### 9.1 Model 1: Proximal Policy Optimization (`PPOAgent`)

#### A. Design Philosophy
PPO is an **on-policy Actor-Critic** algorithm designed to address the training instability of standard policy gradient methods. In duty-cycle scheduling, an unconstrained gradient step can collapse the policy into pure dead-reckoning or continuous ranging. PPO restricts policy updates via a **clipped surrogate objective**, ensuring monotonic policy improvement.

```
PPO Architecture:
State Obs s_t (16-D) ---> [Actor Backbone: Linear(128) -> Tanh -> Linear(128) -> Tanh]
                                |                                    |
                                v (Continuous)                       v (Discrete)
                  [actor_mean, actor_log_std]                 [actor_logits]
                                |                                    |
                                v                                    v
                  Normal(mean, std) Distribution              Categorical Distribution
                                |                                    |
                                v                                    v
                     Action: [T_cycle, rho]                   Discrete Index

State Obs s_t (16-D) ---> [Critic: Linear(128) -> Tanh -> Linear(128) -> Tanh -> Linear(1)]
                                |
                                v
                       State Value V(s_t)
```

#### B. Mathematical Formulation
PPO optimizes the clipped surrogate objective:
$$L^{\text{CLIP}}(\theta) = \hat{\mathbb{E}}_t \left[ \min\left( r_t(\theta) \hat{A}_t, \, \operatorname{clip}(r_t(\theta), 1 - \epsilon, 1 + \epsilon) \hat{A}_t \right) \right]$$
where the probability ratio is defined as:
$$r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)}$$

Advantages $\hat{A}_t$ are computed via Generalized Advantage Estimation (GAE):
$$\hat{A}_t^{\text{GAE}(\gamma, \lambda)} = \sum_{l=0}^{\infty} (\gamma \lambda)^l \delta_{t+l}^V$$
$$\delta_t^V = R_{t+1} + \gamma V_\phi(s_{t+1}) - V_\phi(s_t)$$

The composite loss function incorporates value estimation error and an entropy bonus:
$$L^{\text{PPO}}(\theta, \phi) = -L^{\text{CLIP}}(\theta) + c_1 L^{\text{VF}}(\phi) - c_2 \mathcal{S}[\pi_\theta](s_t)$$
where $L^{\text{VF}}(\phi) = \frac{1}{2} (V_\phi(s_t) - G_t)^2$, $c_1 = \text{value\_coef} = 0.5$, and $c_2 = \text{entropy\_coef} = 0.01$.

#### C. Implementation Analysis
- **Actor-Critic Network:** Defined in `_ActorCriticMLP` (`pulse_rl/agents/ppo_agent.py`). Uses two separate two-layer multi-layer perceptrons (MLP) with $\tanh$ activations. The critic outputs scalar $V(s)$. In continuous mode, the actor outputs mean $\boldsymbol{\mu}(s)$ and a learnable parameter `actor_log_std`.
- **Action Sampling:** In continuous mode, samples are drawn from $\mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\sigma})$, squashed via $\tanh$, and scaled to physical ranges. In discrete mode, logits are sampled via `torch.distributions.Categorical`.
- **Training Update:** Rollouts accumulate across `rollout_horizon = 32` macro-steps before running `update_epochs = 6` mini-batch updates ($B = 32$).

---

### 9.2 Model 2: Soft Actor-Critic (`SACAgent`)

#### A. Design Philosophy
SAC is an **off-policy Actor-Critic** algorithm operating under the **Maximum Entropy RL** framework. Unlike conventional algorithms that maximize expected return alone, SAC augments the objective with policy entropy:
$$J(\pi) = \sum_{t=0}^\infty \mathbb{E}_{(s_t, a_t)} \left[ \gamma^t \left( R(s_t, a_t) + \alpha \mathcal{H}(\pi(\cdot \mid s_t)) \right) \right]$$
where $\mathcal{H}(\pi(\cdot \mid s)) = -\mathbb{E}_{a \sim \pi} [\ln \pi(a \mid s)]$. In duty-cycle scheduling, maximum-entropy exploration prevents premature convergence to local optima, while the off-policy replay buffer improves sample efficiency.

```
SAC Architecture:
State Obs s_t (16-D) ---> [Actor: Linear(128) -> ReLU -> Linear(128) -> ReLU]
                                |
                                +--> mean_layer
                                +--> log_std_layer (clamped [-5.0, 1.5])
                                |
                                v
               Reparameterized Normal Sample: u = mean + std * eps
                                |
                                v
              Squashed Action: a = tanh(u) -> Scale to Bounds

[State s_t, Action a_t] ---> [Twin Critic Q1 & Q2: Linear(130) -> ReLU -> Linear(128) -> Linear(1)]
                                |
                                v
                 Q1(s_t, a_t) and Q2(s_t, a_t)
                 Target: min(Q1_target, Q2_target) - alpha * log_pi
```

#### B. Mathematical Formulation
1. **Twin-Critic Architecture:** To mitigate positive overestimation bias in the target values, SAC trains two independent critics $Q_{\phi_1}$ and $Q_{\phi_2}$, computing the Bellman target using their minimum:
   $$y = R_t + \gamma (1 - d_t) \left( \min_{i=1,2} Q_{\phi_{\text{targ}, i}}(s_{t+1}, \tilde{a}_{t+1}) - \alpha \ln \pi_\theta(\tilde{a}_{t+1} \mid s_{t+1}) \right)$$
   $$L(\phi_i) = \mathbb{E}_{(s, a, r, s', d) \sim \mathcal{D}} \left[ \left( Q_{\phi_i}(s, a) - y \right)^2 \right]$$
2. **Actor Optimization:** Uses the reparameterization trick $a_\theta(s, \xi) = \tanh(\boldsymbol{\mu}_\theta(s) + \boldsymbol{\sigma}_\theta(s) \odot \xi)$ with $\xi \sim \mathcal{N}(0, \mathbf{I})$:
   $$L(\theta) = \mathbb{E}_{s \sim \mathcal{D}, \xi \sim \mathcal{N}} \left[ \alpha \ln \pi_\theta(a_\theta(s, \xi) \mid s) - \min_{i=1,2} Q_{\phi_i}(s, a_\theta(s, \xi)) \right]$$
3. **Automatic Temperature Tuning:** The entropy coefficient $\alpha$ is dynamically adjusted by descending the objective:
   $$L(\alpha) = \mathbb{E}_{s \sim \mathcal{D}, a \sim \pi} \left[ -\alpha \left( \ln \pi(a \mid s) + \bar{\mathcal{H}} \right) \right]$$
   where target entropy is set to $\bar{\mathcal{H}} = -2.0$ (the negative dimension of the continuous action space).

#### C. Implementation Analysis
- **Replay Buffer:** Backed by an internal ring buffer with capacity $|\mathcal{D}| = 20,000$.
- **Target Network Updates:** Soft Polyak target smoothing is executed after every training step with coefficient $\tau = 0.01$.

---

### 9.3 Model 3: Double Dueling Deep Q-Network (`DoubleDQNAgent`)

#### A. Design Philosophy
DoubleDQN evaluates the discrete formulation of the duty-cycling problem ($|\mathcal{A}| = 30$). Conventional DQN suffers from severe maximization bias due to using the same network to both select and evaluate actions:
$$y^{\text{DQN}} = R_{t+1} + \gamma \max_a Q(s_{t+1}, a; \theta^-)$$
Double Q-Learning decouples action selection from action evaluation.

```
Double Dueling DQN Architecture:
State Obs s_t (16-D) ---> [Feature Backbone: Linear(128) -> ReLU -> Linear(128) -> ReLU]
                                          |
                      +-------------------+-------------------+
                      |                                       |
                      v                                       v
      [Value Stream: Linear(64) -> Linear(1)]   [Advantage Stream: Linear(64) -> Linear(30)]
                      |                                       |
                      v                                       v
                  V(s_t) [Scalar]                         A(s_t, a) [30-D]
                      \                                       /
                       \                                     /
                        v                                   v
                         Q(s_t, a) = V(s_t) + (A(s_t, a) - mean(A))
```

#### B. Mathematical Formulation
1. **Decoupled Bellman Target:**
   $$y^{\text{DoubleDQN}} = R_{t+1} + \gamma (1 - d_t) Q\left(s_{t+1}, \, \arg\max_{a'} Q(s_{t+1}, a'; \theta); \, \theta^-\right)$$
   The online network $\theta$ selects the optimal action, while the target network $\theta^-$ evaluates its value.
2. **Dueling Network Architecture:**
   The network bifurcates after shared feature extraction into a scalar State-Value stream $V(s)$ and an Advantage stream $A(s, a)$. The streams are recombined with mean-centering for identifiability:
   $$Q(s, a; \theta) = V(s; \theta_V) + \left( A(s, a; \theta_A) - \frac{1}{|\mathcal{A}|} \sum_{a' \in \mathcal{A}} A(s, a'; \theta_A) \right)$$
   This allows the network to learn which states are fundamentally hazardous (e.g., high NLOS and high turning rates) without needing to evaluate the outcome of every individual action.

#### C. Implementation Analysis
- **Exploration Schedule:** Implements linear $\epsilon$-greedy exploration decaying from $\epsilon_{\text{start}} = 1.0$ down to $\epsilon_{\text{end}} = 0.05$ over $500$ macro-steps.
- **Loss Function:** Uses Huber loss (`smooth_l1_loss`), providing quadratic convergence near zero error and linear bounds during large TD-error transients.

---

### 9.4 Model 4: Recurrent Gated Recurrent Unit (`RecurrentGRUAgent`)

#### A. Design Philosophy
Under POMDP conditions, single-step observation vectors cannot fully resolve internal bias states. `RecurrentGRUAgent` introduces an explicit recurrent hidden state $\mathbf{h}_t$, allowing the agent to remember temporal motion histories across sequential macro-steps.

```
Recurrent GRU Architecture:
Macro-Step t-1 Hidden State h_{t-1} ----+
                                        |
State Obs s_t (16-D) ---> [Encoder] --->+---> [GRU Cell (64-D)] ---> Hidden State h_t
                                                    |
                      +-----------------------------+-----------------------------+
                      |                                                           |
                      v                                                           v
   [Actor Mean: Linear(64) -> 2]                                     [Critic: Linear(64) -> 1]
   [Actor LogStd: Parameter(2)]                                                   |
              |                                                                   v
              v                                                           Value V(s_t, h_t)
   Normal(mean, std) -> Tanh Squashing -> Bounds
```

#### B. Mathematical Formulation
The recurrent update tracks hidden representations over time:
$$\mathbf{x}_t = \operatorname{SiLU}(\operatorname{LayerNorm}(\mathbf{W}_e \mathbf{s}_t + \mathbf{b}_e))$$
$$\mathbf{h}_t = \operatorname{GRUCell}(\mathbf{x}_t, \mathbf{h}_{t-1})$$
The actor and critic evaluate directly on the recurrent manifold $\mathbf{h}_t$:
$$\boldsymbol{\mu}_t = \mathbf{W}_\mu \mathbf{h}_t + \mathbf{b}_\mu, \quad V_t = \mathbf{W}_v \mathbf{h}_t + b_v$$
Gradients are propagated back through time (BPTT) across unrolled multi-step trajectories.

---

### 9.5 Model 5: Domain Heuristic Controller (`AdaptiveHeuristicAgent`)
Serves as an expert rule-based baseline utilizing physical domain knowledge:
- **Condition 1 (Stationary / ZUPT):** If stillness ratio $s_t[5] > 0.7$, positional covariance $s_t[9] < 0.3$, and error $s_t[12] < 0.25$:
  $$\implies T_{\text{cycle}} = 8.0\text{ s}, \quad \rho_{\text{imu}} = 0.85 \quad (85\% \text{ sleep})$$
- **Condition 2 (Dynamic Maneuvers / High Uncertainty):** If mean turning rate $s_t[2] > 0.35$, covariance $s_t[9] > 0.35$, or error $s_t[12] > 0.30$:
  $$\implies T_{\text{cycle}} = 2.0\text{ s}, \quad \rho_{\text{imu}} = 0.20 \quad (20\% \text{ sleep})$$
- **Condition 3 (Nominal Kinematics):** Default smooth motion:
  $$\implies T_{\text{cycle}} = 5.0\text{ s}, \quad \rho_{\text{imu}} = 0.55 \quad (55\% \text{ sleep})$$

---

### 9.6 Model 6: Static Baselines (`FixedSchedule`, `AlwaysUWB`, `AlwaysIMU`)
- **`FixedSchedule`:** Static schedule maintaining $T_{\text{cycle}} = 6.0\text{ s}$ and $\rho_{\text{imu}} = 0.50$.
- **`AlwaysUWB`:** Continuous fusion maintaining $\rho_{\text{imu}} = 0.0$. Represents maximum positioning accuracy and upper-bound energy consumption.
- **`AlwaysIMU`:** Complete UWB shutdown maintaining $\rho_{\text{imu}} = 1.0$. Represents minimum power consumption ($19.8\text{ mW}$) with unbounded trajectory divergence.

---

### 9.7 Scientific Comparison Matrix

| Model Architecture | Learning Paradigm | Action Space | Sample Efficiency | Computational Complexity | Convergence Stability | Suitable Research Use Case |
|---|---|---|---|---|---|---|
| **PPO** | On-Policy Actor-Critic | Continuous & Discrete | Moderate | Low ($\mathcal{O}(N)$ MLP) | High (Clipped updates) | Standard baseline for robust policy optimization |
| **SAC** | Off-Policy Max-Entropy | Continuous | Very High (Replay Buffer)| Moderate (Twin Q updates)| High (Entropy-regularized) | Recommended for finding optimal continuous duty-cycles |
| **DoubleDQN** | Off-Policy Value-Based | Discrete ($|\mathcal{A}|=30$) | High | Low | Moderate ($\epsilon$-decay dependent) | Coarse discrete scheduling grids |
| **RecurrentGRU** | On-Policy Recurrent AC | Continuous | Moderate | Moderate (BPTT through time)| Moderate | Non-Markovian environments with high sensor bias drift |
| **AdaptiveHeuristic** | Rule-Based (No learning)| Continuous | Infinite (Zero-shot) | Negligible ($\mathcal{O}(1)$ rules) | Absolute | Benchmarking RL against expert human heuristics |
| **AlwaysUWB** | Static Reference | None ($\rho=0.0$) | N/A | None | Constant | Upper bound on accuracy; lower bound on battery life |
| **AlwaysIMU** | Static Reference | None ($\rho=1.0$) | N/A | None | Degrades rapidly | Quantifying drift rates; lower bound on energy consumption |

---

## 10. Training Statistics, Telemetry, and Diagnostics

The training harness (`pulse_rl/train.py`) logs structured JSON events prefixed with `[PULSE_RL]` across stdout, which are parsed by `AITrainingWindow` to drive live graphical dashboards.

### 10.1 Real-Time Macro-Step Metrics
Emitted after every macro-step execution:
```json
[PULSE_RL] {
  "event": "macro_step",
  "episode": 1,
  "macro_step": 12,
  "micro_steps": 2400,
  "horizon_k": 200,
  "duty_cycle_period": 6.842,
  "imu_only_percentage": 0.650,
  "reward": -1.2415,
  "cumulative_reward": -14.8520,
  "mean_error_m": 0.2850,
  "mean_power_mW": 65.420,
  "power_saved_percent": 56.40,
  "update": {
    "policy_loss": -0.01254,
    "value_loss": 0.04512,
    "entropy": 2.8120
  }
}
```

### 10.2 Episode Summary Telemetry
Emitted upon episode completion:
```json
[PULSE_RL] {
  "event": "episode_end",
  "episode": 1,
  "episode_reward": -38.4120,
  "mean_error_m": 0.2640,
  "mean_power_mW": 72.150,
  "mean_power_saved_percent": 52.30,
  "mean_period_s": 5.840,
  "mean_imu_only_pct": 0.610,
  "elapsed_s": 14.85
}
```

### 10.3 Cumulative Total Energy Benchmarking
To assess energy optimization relative to standard baselines, `AITrainingEngine` tracks cumulative energy in micro-Joules ($\mu\text{J}$), converted to milli-Joules ($\text{mJ}$) for visualization:
$$E_{\text{agent}}(t) = \int_0^t P_{\text{agent}}(\tau) \, d\tau \quad (\text{mJ})$$
$$E_{\text{ref, UWB}}(t) = \int_0^t P_{\text{ref, UWB}}(\tau) \, d\tau \quad (\text{mJ, Upper Bound})$$
$$E_{\text{ref, IMU}}(t) = \int_0^t P_{\text{ref, IMU}}(\tau) \, d\tau \quad (\text{mJ, Lower Bound})$$

An effective RL agent maintains energy consumption strictly between the upper and lower bounds:
$$E_{\text{ref, IMU}}(t) < E_{\text{agent}}(t) \ll E_{\text{ref, UWB}}(t)$$
while maintaining mean localization error below $e_{\text{target}}$.

### 10.4 Live Telemetry and GUI Reflection
The GUI window `AITrainingWindow` presents these metrics across two tabs:
- **Tab 1 (`📊 Live Telemetry`):**
  1. *Localization Error (m) vs. Target Line ($0.35\text{ m}$)*
  2. *Tag Power Consumption (mW) [Agent Instant Power vs. Time]*
  3. *RL Schedule Dynamics [$T_{\text{cycle}}$ and $\rho_{\text{imu}} \times 10$]*
  4. *Macro-Step Reward [$R_t$ per decision]*
- **Tab 2 (`⚡ Total Energy & Cumulative Reward`):**
  1. *Total Energy Consumption (mJ):* Plots $E_{\text{agent}}(t)$ against $E_{\text{ref, UWB}}(t)$ (dashed coral) and $E_{\text{ref, IMU}}(t)$ (dashed teal).
  2. *Cumulative Reward Function:* Plots intra-episode cumulative reward and multi-episode total reward.

---

## 11. Model Lifecycle, Persistence, and Evaluation

```
               [Start Training Session]
                          |
                          v
         +----------------------------------+
         | Parse CLI Arguments & Flags      |
         +----------------------------------+
                          |
                          v
         +----------------------------------+
         | Instantiate Environment & Agent  |
         +----------------------------------+
                          |
             Yes          v
    +---------------- Checkpoint Loaded?
    |                     | No
    v                     v
[Load Weights]     [Initialize Random Weights]
    |                     |
    +--------+------------+
             |
             v
+--------------------------------------------+
| Episode Loop: ep = 1 .. Episodes           |
|   - env.reset()                            |
|   - Macro-Step Loop: m = 1 .. Max_Steps    |
|       - Action Selection                   |
|       - Environment Step (K micro-steps)   |
|       - Buffer Insertion & Policy Update   |
|   - Evaluate Cumulative Return             |
+--------------------------------------------+
             |
             v
+--------------------------------------------+
| Best Checkpoint Criteria Met?              |
| (ep_reward >= best_reward)                 |
+--------------------------------------------+
       |                         |
       | Yes                     | No
       v                         v
[Save *_best.pt]         [Save *_latest.pt]
       |                         |
       +------------+------------+
                    |
                    v
          [Training Concluded]
```

### 11.1 Checkpointing Protocol
Trained neural network weights and optimizer states are serialized using PyTorch's native `torch.save` interface into `runs/rl_checkpoints/`:
- `<agent>_latest.pt`: Saved after every completed episode.
- `<agent>_best.pt`: Overwritten when episode reward exceeds historical maximums ($G_{\text{ep}} > G_{\text{best}}$).

Saved checkpoints contain:
```python
{
    "agent_name": self.AGENT_NAME,
    "action_mode": self.action_mode,
    "obs_dim": self.obs_dim,
    "period_bounds": (self.period_min, self.period_max),
    "state_dict": self.net.state_dict(),
    "optimizer": self.optimizer.state_dict(),
}
```

### 11.2 Deterministic Evaluation Mode
Passing `--eval-only` (or checking `Evaluation Only` in the GUI) disables stochastic exploration and gradient updates:
- **PPO:** Selects the distribution mean $\mathbf{a} = \boldsymbol{\mu}(s)$ directly.
- **SAC:** Bypasses normal noise injection, setting $\mathbf{u} = \boldsymbol{\mu}(s)$.
- **DoubleDQN:** Forces greedy evaluation ($\epsilon = 0.0$).

### 11.3 Inter-Session Knowledge Retention
When resuming training or performing cross-environment evaluation, checkpoints are reloaded via `--load-checkpoint <path>`. The agent initializes network weights, maps device tensors, restores optimizer state, and resumes optimization from the loaded state.

---

## 12. Mermaid System Diagrams and Process Visualizations

### Diagram 1: Complete RL Training Architecture
```mermaid
flowchart TD
    subgraph Host["Host Application Space"]
        MainWindow["LocalizationApp (Main Window)"]
        SnapshotEngine["Map & Parameter Snapshot Engine (map_snapshot.py)"]
    end

    subgraph TrainingEnv["Isolated AI Training Environment"]
        Worker["TrainingWorker (Background Thread)"]
        SimEngine["AITrainingEngine (Multi-Agent Physics & EKF)"]
        Filter["DutyCycleUwbImuFusionNaAekf2Algorithm"]
        GymServer["AIGymServer (TCP Server: Port 5555)"]
    end

    subgraph RLSubsystem["PULSE RL Subsystem (pulse_rl)"]
        TCPClient["PulseTCPClient (Protocol v3)"]
        GymEnv["PulseDutyCycleEnv (Gymnasium Interface)"]
        Features["ObservationExtractor (16-D Feature Vector)"]
        Rewards["DutyCycleRewardCalculator (5-Term Objective)"]
        Agent["RL Agent (PPO / SAC / DoubleDQN / GRU)"]
    end

    MainWindow -->|Capture One-Way Snapshot| SnapshotEngine
    SnapshotEngine -->|Seed Configuration| Worker
    Worker --> SimEngine
    SimEngine --> Filter
    Worker <--> GymServer
    GymServer <-->|Newline-Delimited JSON| TCPClient
    TCPClient <--> GymEnv
    GymEnv --> Features
    GymEnv --> Rewards
    GymEnv <--> Agent
```

### Diagram 2: Two-Tier Temporal Execution and Step Dynamics
```mermaid
sequenceDiagram
    autonumber
    participant Agent as RL Agent
    participant Env as PulseDutyCycleEnv
    participant Engine as AITrainingEngine
    participant Filter as NA-AEKF v2 Filter

    Agent->>Env: step(action = [T_cycle, rho_imu])
    Env->>Env: Decode & Bound Action Parameters
    Env->>Env: Calculate Horizon: K = round(T_cycle / dt)
    
    loop Micro-Steps k = 1 to K
        Env->>Engine: step(action_payload)
        Engine->>Engine: Move Tag Kinematics (dt)
        Engine->>Engine: Synthesize UWB Ranges & IMU Readings
        Engine->>Filter: update(AlgorithmInput)
        
        alt Phase Clock < T_imu
            Filter->>Filter: Execute IMU-Only Dead Reckoning (UWB OFF)
        else Phase Clock >= T_imu
            Filter->>Filter: Execute Full NA-AEKF Fusion (UWB ON)
        end
        
        Filter-->>Engine: AlgorithmOutput (State, Covariance, Mode)
        Engine->>Engine: Calculate Instant Power & Energy Accrual
        Engine-->>Env: Micro-Step State Dict
    end

    Env->>Env: ObservationExtractor.extract(K states) -> s_{t+1}
    Env->>Env: DutyCycleRewardCalculator.compute(stats) -> R_t
    Env-->>Agent: return (s_{t+1}, R_t, terminated, truncated, info)
```

### Diagram 3: Action Selection, Bounding, and Execution Workflow
```mermaid
flowchart LR
    Obs["Observation Vector s_t (16-D)"] --> Net{"Policy Network"}
    
    Net -->|Continuous| ActorMu["Mean Vector μ_t"]
    Net -->|Continuous| ActorStd["Std Dev σ_t"]
    ActorMu & ActorStd --> Sample["Sample: u_t ~ N(μ_t, σ_t)"]
    Sample --> Tanh["Squash: tanh(u_t) in [-1, 1]"]
    Tanh --> Scale["Affine Scale to [T_min, T_max] x [0, 1]"]
    
    Net -->|Discrete| Logits["Action Logits (30-D)"]
    Logits --> Categorical["Sample Categorical or Argmax"]
    Categorical --> GridLookup["Lookup in 6x5 Action Table"]
    
    Scale --> ActionOut["Final Action: (T_cycle, rho_imu)"]
    GridLookup --> ActionOut
    
    ActionOut --> FilterInject["Injected into NA-AEKF v2 Filter"]
```

### Diagram 4: Multi-Objective Reward Evaluation Flowchart
```mermaid
flowchart TD
    Stats["MacroWindowStats (Aggregated over K ticks)"] --> ErrorTerm["Mean Error: e_mean"]
    Stats --> PowerTerm["Mean Power: P_mean"]
    Stats --> Baseline["UWB Reference Power: P_ref"]
    Stats --> PreviousAct["Previous Action: a_{t-1}"]

    ErrorTerm --> R_acc["R_accuracy = -α * e_mean"]
    
    ErrorTerm --> CheckTarget{"e_mean > e_target?"}
    CheckTarget -->|Yes| R_viol["R_violation = -γ_viol * (e_mean - e_target)²"]
    CheckTarget -->|No| R_viol_zero["R_violation = 0.0"]

    PowerTerm & Baseline --> R_energy["R_energy = -β * (P_mean / P_ref)"]

    CheckTarget -->|No| R_bonus["R_bonus = δ_bonus * (1 - P_mean/P_ref) * Margin"]
    CheckTarget -->|Yes| R_bonus_zero["R_bonus = 0.0"]

    PreviousAct --> R_smooth["R_smooth = -ζ * (ΔT_norm² + Δrho²)"]

    R_acc & R_viol & R_viol_zero & R_energy & R_bonus & R_bonus_zero & R_smooth --> Sum["Composite Scalar Reward: R_t"]
```

---

## 13. Critical Review, Implementation Audit, and Research Roadmap

### 13.1 Identified Architectural Strengths
1. **Strict Decoupled Sandboxing:** Isolating the training environment from the primary application workspace prevents side-effects and crashes in user-facing sessions.
2. **Dual-Mode Co-Simulation:** Supporting both networked Protocol v3 TCP streaming (for live GUI visualization) and direct in-process engine instantiation (for high-speed training) balances observability and sample throughput.
3. **Multi-Objective Reward Engineering:** Incorporating target error barriers ($\gamma_{\text{viol}}$), energy bonuses ($\delta_{\text{bonus}}$), and action regularization ($\zeta$) prevents the degenerate policies common in naive accuracy-power formulations.
4. **Reference Baseline Normalization:** Tracking parallel Always-UWB and IMU-Only energy models provides mathematically normalized efficiency metrics that remain valid across varying anchor counts and transceiver configurations.

### 13.2 Technical Limitations and Observability Bottlenecks
1. **Ground-Truth Observability Dependency:** Feature index `[12]` (`mean_error_norm`) relies on ground-truth simulation positions. In real-world robotic deployments where true positions are unobservable, policies trained on this feature will encounter covariate shift. The environment must be trained with `include_gt_error_in_obs=False` when developing real-world deployable models.
2. **State Window Averaging and Information Loss:** Aggregating $K$ micro-steps into scalar window statistics discards high-frequency inertial signatures (such as gait phase impacts or localized vibration frequencies).
3. **Lack of Anchor-Specific Antenna Diversity in Action Space:** The action space controls global UWB power rather than per-anchor ranging schedules. In environments with localized NLOS occlusions, a more efficient policy would selectively range to line-of-sight anchors while disabling ranging to occluded ones.

### 13.3 Prioritized Scientific Recommendations

#### Priority 1: Transition to Belief-State Estimators for Sim-to-Real Transfer
- **Problem:** Real-world tags lack ground-truth positioning feedback.
- **Scientific Impact:** Policies relying on ground-truth error cannot be deployed on physical hardware.
- **Proposed Solution:** Eliminate feature `[12]` (`err_norm`) and train the agent using only filter-internal metrics: innovation sequence statistics ($\mathbf{y}_k = \mathbf{z}_k - \mathbf{h}(\hat{\mathbf{x}}_k)$) and covariance traces ($\operatorname{tr}(\mathbf{P})$).

#### Priority 2: Per-Anchor Selective Ranging Action Spaces
- **Problem:** Current actions toggle all UWB transceivers simultaneously.
- **Scientific Impact:** If 3 anchors have clear line-of-sight and 1 anchor is severely occluded by concrete walls, ranging to all 4 wastes power on degraded measurements.
- **Proposed Solution:** Expand the action space to a multi-discrete vector:
  $$\mathbf{a}_t = \left[ T_{\text{cycle}}, \, \rho_{\text{imu}}, \, m_1, \, m_2, \dots, m_M \right]$$
  where $m_j \in \{0, 1\}$ selectively gates communication with Anchor $j$.

#### Priority 3: Deep Meta-Reinforcement Learning for Non-Stationary Dynamics
- **Problem:** PPO and SAC optimize a single policy across a fixed trajectory distribution. Abrupt transitions (e.g., from slow walking to high-speed drone flight) degrade performance.
- **Scientific Impact:** Real-world motion patterns are highly non-stationary.
- **Proposed Solution:** Implement Model-Agnostic Meta-Learning (MAML) or Recurrent RL over domain-randomized kinematics, enabling the policy to adapt to new motion profiles within a few macro-steps.

---

## 14. References

1. **Sutton, R. S., & Barto, A. G.** (2018). *Reinforcement Learning: An Introduction* (2nd ed.). The MIT Press.
2. **Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O.** (2017). Proximal Policy Optimization Algorithms. *arXiv preprint arXiv:1707.06347*.
3. **Haarnoja, T., Zhou, A., Abbeel, P., & Levine, S.** (2018). Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor. *International Conference on Machine Learning (ICML)*, 1861–1870.
4. **Van Hasselt, H., Guez, A., & Silver, D.** (2016). Deep Reinforcement Learning with Double Q-Learning. *Proceedings of the AAAI Conference on Artificial Intelligence*, 30(1), 2094–2100.
5. **Wang, Z., Schaul, T., Hessel, M., Hasselt, H., Lanctot, M., & Freitas, N.** (2016). Dueling Network Architectures for Deep Reinforcement Learning. *International Conference on Machine Learning (ICML)*, 1995–2003.
6. **Schulman, J., Moritz, P., Levine, S., Jordan, M., & Abbeel, P.** (2016). High-Dimensional Continuous Control Using Generalized Advantage Estimation. *International Conference on Learning Representations (ICLR)*.
7. **Bar-Shalom, Y., Li, X. R., & Kirubarajan, T.** (2001). *Estimation with Applications to Tracking and Navigation: Theory Algorithms and Software*. John Wiley & Sons.
8. **Decawave Ltd.** (2017). *DW1000 User Manual: Data Sheet and Application Notes for Ultra-Wideband Transceiver*. Decawave Inc.
9. **Titterton, D., & Weston, J. L.** (2004). *Strapdown Inertial Navigation Technology* (2nd ed.). IET Radar, Sonar and Navigation Series.
10. **Brockman, G., Cheung, V., Pettersson, L., Schneider, J., Schulman, J., Tang, J., & Zaremba, W.** (2016). OpenAI Gym. *arXiv preprint arXiv:1606.01540*.
