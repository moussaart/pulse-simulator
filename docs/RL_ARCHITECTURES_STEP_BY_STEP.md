# Adaptive Duty-Cycle Control via Deep Reinforcement Learning in PULSE: Architectural Reference & Algorithmic Workflows

## Abstract & System Overview

Modern indoor localization systems combining Ultra-Wideband (UWB) radio ranging with Inertial Measurement Units (IMUs) face a fundamental physical trade-off between **positioning accuracy** and **energy consumption**. While UWB time-of-flight ranging provides centimeter-level localization accuracy, keeping the UWB transceiver continuously active consumes significant power ($\approx 25\text{--}45\,\text{mW}$). Conversely, inertial dead-reckoning via the onboard IMU requires minimal power ($\approx 3.3\,\text{mW}$), but double integration of noisy accelerometer and gyroscope signals causes rapid, unbounded position drift—especially during high-acceleration maneuvers or sharp heading rotations.

To resolve this trade-off dynamically, the **PULSE Framework** (`pulse_rl`) formulates adaptive sensor scheduling as a **Sequential Decision-Making Problem** solved via Deep Reinforcement Learning (DRL). Rather than operating at the raw sensor sampling rate ($200\,\text{Hz}$, $\Delta t = 5\,\text{ms}$), the environment groups $K$ physical micro-steps into a **Macro-Step** window. At the boundaries of each macro-step, an RL agent observes a normalized $16\text{-dimensional}$ state vector summarizing kinematic intensity, filter covariance uncertainty, Non-Line-of-Sight (NLOS) channel degradation, and power consumption, and selects an optimal duty-cycle schedule:

$$\mathbf{a}_t = \big[\, T_{\text{period}},\; \rho_{\text{imu}} \,\big]$$

where $T_{\text{period}} \in [0.5, 12.0]\,\text{s}$ denotes the total duty-cycle duration (`DUTY_CYCLE_PERIOD`) and $\rho_{\text{imu}} \in [0.0, 1.0]$ denotes the fraction of the cycle allocated exclusively to IMU dead-reckoning (`IMU_ONLY_PERCENTAGE`).

This document provides a formal, academic, and pedagogical reference for the complete RL pipeline—from physical environment aggregation to the exact layer topologies, decision workflows, and Critic-guided optimization loops of the four implemented architectures:
1. **Soft Actor-Critic (`SAC`)** — Off-policy, continuous maximum-entropy Actor-Critic with twin Q-networks.
2. **Proximal Policy Optimization (`PPO`)** — On-policy, dual-mode (continuous and discrete) Actor-Critic with clipped surrogate objective.
3. **Double Dueling Deep Q-Network (`DoubleDQN`)** — Off-policy, discrete value-based architecture with separated value and advantage streams.
4. **Recurrent GRU Actor-Critic (`RecurrentGRU`)** — On-policy, sequential Advantage Actor-Critic (A2C) equipped with a Gated Recurrent Unit (GRU) to address partial observability.

---

## 1. End-to-End Closed-Loop System Workflow

The interaction between the PULSE physical simulator, the feature extraction pipeline, the neural policy (Actor), and the value estimator (Critic) follows a structured closed-loop macro-stepping cycle.

```mermaid
flowchart TB
    subgraph Env["1. Physical Simulation Environment (K Micro-Steps at 200 Hz)"]
        direction LR
        S1["3D Kinematics & IMU Sensors"] --> S2["UWB Channel (LOS / NLOS)"]
        S2 --> S3["Duty-Cycled NA-AEKF Filter"]
        S3 --> S4["Hardware Energy Model"]
    end

    subgraph Feat["2. Macro-Step Aggregation & Feature Extraction"]
        direction LR
        F1["Collect K Micro-Step States"] --> F2["Compute MacroWindowStats"]
        F2 --> F3["Normalize into 16-D Vector o_t"]
        F2 --> F4["Compute Multi-Objective Reward r_t"]
    end

    subgraph Agent["3. Deep RL Agent (Actor & Critic Interaction)"]
        direction TB
        A1["Actor / Policy Network"]
        C1["Critic / Value Network"]
        B1["Replay or Rollout Buffer"]
    end

    subgraph Act["4. Physical Schedule Execution"]
        D1["Decode Action: Period T_period & IMU Ratio rho_imu"]
        D2["Configure UWB Sleep (T_imu) & Wake (T_uwb) Windows"]
        D1 --> D2
    end

    Env -->|"Raw Telemetry Stream"| Feat
    F3 -->|"State Input o_t [1, 16]"| A1
    F3 -->|"State Input o_t"| B1
    F4 -->|"Scalar Reward r_t"| B1
    A1 -->|"Selected Action a_t"| Act
    A1 -->|"Action a_t & Log-Prob"| B1
    B1 -->|"Sample Minibatch / Rollout"| C1
    C1 -->|"Value / TD-Error / Advantage Gradient"| A1
    Act -->|"Apply Schedule for Next K Steps"| Env
```

---

## 2. State Space, Energy Calculation & Action Decision Formulation

### 2.1 Observation State from Code (`pulse_rl/features.py`)

At the conclusion of $K$ micro-steps, `ObservationExtractor` ([`pulse_rl/features.py`](file:///c:/Users/tmoussa/Desktop/Irisa%20Job/PULSE%20project/pulse_rl/features.py)) aggregates the $K$ micro-step dictionaries via `summarize_window()` into a structured `MacroWindowStats` dataclass and converts it via `to_feature_vector()` into a 16-dimensional state vector $\mathbf{o}_t \in [-5.0, 5.0]^{16}$ (`OBSERVATION_DIM = 16`).

All arbitrary heuristic divisors (such as `/2.0`, `/3.0`, `/5.0`) and instantaneous power ratios are removed in favor of direct physical quantities and integrated window energy $\eta_{\text{energy}}$:

```python
# From pulse_rl/features.py: ObservationExtractor.to_feature_vector(stats)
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

#### The 16-Dimensional Observation Vector ($\mathbf{o}_t \in \mathbb{R}^{16}$)

| Domain | Index | Feature Identifier (`MacroWindowStats`) | Mathematical Formula | Physical Meaning |
| :--- | :---: | :--- | :--- | :--- |
| **IMU Kinematics** | `0` | `acc_norm_mean` | $\frac{1}{K}\sum_{k=1}^K \|\mathbf{a}_k\| - g_{\text{offset}}$ | Mean dynamic linear acceleration excess above gravity ($\text{m/s}^2$, where $g_{\text{offset}} = 9.81$ for 3D IMU, $0$ for planar). |
| | `1` | `acc_norm_std` | $\operatorname{std}(\|\mathbf{a}_{1:K}\|)$ | Standard deviation of acceleration magnitude ($\text{m/s}^2$) representing motion intensity and vibration. |
| | `2` | `gyro_z_abs_mean` | $\frac{1}{K}\sum_{k=1}^K \|\omega_{z,k}\|$ | Mean yaw angular velocity ($\text{rad/s}$); high rotational rate accelerates dead-reckoning drift. |
| | `3` | `gyro_z_abs_max` | $\max_{k=1..K} \|\omega_{z,k}\|$ | Peak yaw angular velocity ($\text{rad/s}$) capturing sharp rotational maneuvers. |
| | `4` | `heading_change_norm` | $\frac{\|\Delta \psi\|}{\pi}$ | Net heading rotation across the $K$-step window normalized by $\pi \in [0, 1]$. |
| | `5` | `zupt_ratio` | $\frac{1}{K}\sum_{k=1}^K \mathbb{I}(\text{ZUPT}_k)$ | Fraction of micro-steps where Zero-Velocity Update (stationary state) is triggered $\in [0, 1]$. |
| | `6` | `acc_xy_mag` | $\sqrt{a_{x,K}^2 + a_{y,K}^2}$ | Instantaneous horizontal acceleration magnitude ($\text{m/s}^2$) at the end of the macro-window. |
| **Energy Telemetry** | `7` | `normalized_energy_saved` | $\eta_{\text{energy}} = \operatorname{clip}\!\left(\frac{E_{\max} - E_{\text{agent}}}{E_{\max} - E_{\min}}, 0, 1\right)$ | Normalized energy saved during the macro-window relative to the min/max energy bounds $\in [0, 1]$. |
| | `8` | `uwb_active_ratio` | $\frac{1}{K}\sum_{k=1}^K \mathbb{I}(\text{UWB\_open}_k)$ | Fraction of micro-steps where the UWB radio window was open (active ranging) $\in [0, 1]$. |
| **Uncertainty & Channel** | `9` | `pos_cov_trace_log` | $\ln(1 + \operatorname{tr}(\mathbf{P}_{\text{pos}}))$ | Log-compressed trace of the EKF position error covariance matrix $\mathbf{P}_{\text{pos}} = \sigma_x^2 + \sigma_y^2$. |
| | `10` | `time_since_uwb_norm` | $\frac{t_{\text{since\_uwb}}}{T_{\max}}$ | Elapsed time since the last valid UWB correction normalized by $T_{\max}$. |
| | `11` | `nlos_ratio` | $\frac{N_{\text{NLOS}}}{N_{\text{anchors}}}$ | Proportion of anchors obstructed by Non-Line-of-Sight (NLOS) conditions $\in [0, 1]$. |
| | `12` | `mean_error_m` | $\bar{e}_t = \frac{1}{K}\sum_{k=1}^K e_k$ | Mean Euclidean positioning error ($\text{m}$) over the window ($0.0$ when `include_gt_error=False`). |
| | `13` | `error_trend_m` | $\Delta e_t = e_K - e_1$ | Net positioning error change ($\text{m}$) across the window ($>0$ indicates filter divergence, $<0$ convergence). |
| **Schedule Memory** | `14` | `period_norm` | $\frac{T_{\text{period}} - T_{\min}}{T_{\max} - T_{\min}}$ | Currently active duty-cycle period normalized to $[0, 1]$. |
| | `15` | `imu_only_pct` | $\rho_{\text{imu}}$ | Currently active IMU-only dead-reckoning fraction in $[0, 1]$. |

Finally, the 16-D vector is sanitized and bounded via `np.clip(np.nan_to_num(vec, nan=0.0, posinf=5.0, neginf=-5.0), -5.0, 5.0)`.

---

### 2.2 Step-by-Step Energy Calculation ($\eta_{\text{energy}}$, $E_{\min}$, and $E_{\max}$)

In [`pulse_rl/features.py`](file:///c:/Users/tmoussa/Desktop/Irisa%20Job/PULSE%20project/pulse_rl/features.py) (`summarize_window`, lines 255–269), energy evaluation is performed strictly in terms of **integrated energy (in micro-Joules, $\mu\text{J}$)** over the macro-window of $K$ micro-steps rather than instantaneous power:

1. **Agent Window Energy ($E_{\text{agent}}$ / `window_energy_agent_uJ`)**:
   The actual energy consumed by the tag over the $K$ micro-steps under the agent's selected duty-cycle schedule $(T_{\text{period}}, \rho_{\text{imu}})$:
   $$E_{\text{agent}} = \sum_{k=1}^{K} E_{\text{step}, k} \quad (\mu\text{J})$$
   During the IMU-only phase ($T_{\text{imu}}$), the UWB transceiver sleeps and only IMU energy is consumed; during the hybrid phase ($T_{\text{uwb}}$), both UWB two-way ranging and IMU energy are consumed.

2. **Maximum Reference Energy ($E_{\max}$ / `window_energy_ref_uwb_uJ`)**:
   Represents the **upper energy bound** ($0\%$ energy saved): the energy that would be consumed over the exact same $K$ micro-steps if the UWB radio and IMU were kept **continuously active ($100\%$ UWB+IMU fusion, $\rho_{\text{imu}} = 0.0$)** at every micro-step:
   $$E_{\max} = E_{\text{ref, UWB}} = \sum_{k=1}^{K} E_{\text{ref, UWB}, k} \quad (\mu\text{J})$$

3. **Minimum Reference Energy ($E_{\min}$ / `window_energy_ref_imu_uJ`)**:
   Represents the **lower physical energy bound** ($100\%$ UWB radio energy saved): the baseline energy consumed over the $K$ micro-steps if the UWB radio remained **permanently OFF in sleep mode ($100\%$ IMU-only dead-reckoning, $\rho_{\text{imu}} = 1.0$)** and only the onboard IMU was active:
   $$E_{\min} = E_{\text{ref, IMU}} = \sum_{k=1}^{K} E_{\text{ref, IMU}, k} \quad (\mu\text{J})$$

4. **Normalized Energy Saved ($\eta_{\text{energy}}$ / `normalized_energy_saved`)**:
   The controllable energy span is $\Delta E_{\text{span}} = \max(E_{\max} - E_{\min}, 10^{-6})$. The normalized energy saved $\eta_{\text{energy}} \in [0.0, 1.0]$ measures how much of the avoidable UWB ranging energy was conserved by the agent:
   $$\eta_{\text{energy}} = \operatorname{clip}\!\left(\frac{E_{\max} - E_{\text{agent}}}{E_{\max} - E_{\min}},\; 0.0,\; 1.0\right)$$
   * If $E_{\text{agent}} = E_{\max}$ (UWB always active), then $\eta_{\text{energy}} = 0.0$.
   * If $E_{\text{agent}} = E_{\min}$ (UWB always sleeping, pure IMU), then $\eta_{\text{energy}} = 1.0$.

---

### 2.3 Action Space & Sequential Action Decision (`pulse_rl/env.py`)

#### Physical Action Parameters
At each macro-step $t$, the agent selects a 2D scheduling action $\mathbf{a}_t$ for the target filter (`DutyCycleUwbImuFusionNaAekf2Algorithm`):
$$\mathbf{a}_t = \big[\, T_{\text{period}},\; \rho_{\text{imu}} \,\big]$$
* **`duty_cycle_period` ($T_{\text{period}} \in [T_{\min}, T_{\max}] = [0.5, 12.0]\,\text{s}$)**: Total duration of one complete duty cycle.
* **`imu_only_percentage` ($\rho_{\text{imu}} \in [0.0, 1.0]$)**: Fraction of $T_{\text{period}}$ during which the UWB radio is turned OFF and localization relies purely on IMU dead-reckoning.

#### Mathematical Formulation of the Continuous Action Function
In the continuous environment ($\mathcal{A}_{\text{cont}} = [T_{\min}, T_{\max}] \times [0.0, 1.0] = [0.5\,\text{s}, 12.0\,\text{s}] \times [0.0, 1.0] \subset \mathbb{R}^2$), continuous Actor-Critic agents (**SAC**, **PPO Continuous**, **Recurrent GRU**) compute $\mathbf{a}_t = [T_{\text{period}},\, \rho_{\text{imu}}]^T$ from observation $\mathbf{o}_t \in \mathbb{R}^{16}$ via:

1. **Latent Representation & Gaussian Parameterization**:
   $$\mathbf{h}_t = f_\theta(\mathbf{o}_t), \qquad \boldsymbol{\mu}_t = \mathbf{W}_\mu \mathbf{h}_t + \mathbf{b}_\mu \in \mathbb{R}^2, \qquad \boldsymbol{\sigma}_t = \exp\!\big(\operatorname{clip}(\log \boldsymbol{\sigma}_t,\, \ell_{\min},\, \ell_{\max})\big) \in \mathbb{R}_+^2$$
2. **Pre-Squashed Action Sampling**:
   $$\mathbf{u}_t = \begin{bmatrix} u_0 \\ u_1 \end{bmatrix} = \begin{cases} \boldsymbol{\mu}_t + \boldsymbol{\sigma}_t \odot \boldsymbol{\epsilon}_t, \quad \boldsymbol{\epsilon}_t \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_2) & \text{(Training)} \\[4pt] \boldsymbol{\mu}_t & \text{(Deterministic Evaluation)} \end{cases}$$
3. **Hyperbolic Tangent ($\tanh$) Squashing & Jacobian Log-Density**:
   $$\tilde{\mathbf{a}}_t = \begin{bmatrix} \tilde{a}_0 \\ \tilde{a}_1 \end{bmatrix} = \tanh(\mathbf{u}_t) = \begin{bmatrix} \dfrac{e^{u_0} - e^{-u_0}}{e^{u_0} + e^{-u_0}} \\[6pt] \dfrac{e^{u_1} - e^{-u_1}}{e^{u_1} + e^{-u_1}} \end{bmatrix} \in [-1.0, 1.0]^2$$
   $$\ln \pi_\theta(\tilde{\mathbf{a}}_t \mid \mathbf{o}_t) = \sum_{i=0}^{1} \left( \ln \mathcal{N}(u_i;\, \mu_i, \sigma_i^2) - \ln\!\big(1 - \tanh^2(u_i) + 10^{-6}\big) \right)$$
4. **Affine Mapping to Physical Environment Bounds (`_to_physical_act` / `_scale_squashed_to_bounds`)**:
   $$p_{\text{norm}} = 0.5 \cdot (\tilde{a}_0 + 1.0) \in [0.0, 1.0], \qquad \rho_{\text{norm}} = 0.5 \cdot (\tilde{a}_1 + 1.0) \in [0.0, 1.0]$$
   $$T_{\text{period}} = T_{\min} + 0.5 \cdot (\tilde{a}_0 + 1.0) \cdot (T_{\max} - T_{\min}), \qquad \rho_{\text{imu}} = \operatorname{clip}\!\big(0.5 \cdot (\tilde{a}_1 + 1.0),\, 0.0,\, 1.0\big)$$
   *(In discrete mode `action_mode="discrete"`, **Double DQN** and **PPO Discrete** select index $k_t \in \{0, \dots, 29\}$ over $\mathcal{T}_{\text{grid}} \times \mathcal{R}_{\text{grid}}$, decoded as $T_{\text{period}} = \mathcal{T}_{\text{grid}}[\lfloor k_t / 5 \rfloor]$ and $\rho_{\text{imu}} = \mathcal{R}_{\text{grid}}[k_t \bmod 5]$).*

#### Step-by-Step Action Decision & Execution Mechanism
When `env.step(action)` is called in [`pulse_rl/env.py`](file:///c:/Users/tmoussa/Desktop/Irisa%20Job/PULSE%20project/pulse_rl/env.py):
1. **Action Decoding (`decode_action`)**: Converts the raw policy output (continuous 2D vector, discrete index $k \in \{0, \dots, 29\}$, or dictionary) and clamps it to $T_{\text{period}} \in [0.5, 12.0]\,\text{s}$ and $\rho_{\text{imu}} \in [0.0, 1.0]$.
2. **Window Allocation inside the Filter**:
   The duty-cycle period is partitioned into two sequential sub-windows:
   $$T_{\text{imu}} = T_{\text{period}} \cdot \rho_{\text{imu}} \quad \text{(UWB OFF: Pure IMU Dead-Reckoning)}$$
   $$T_{\text{uwb}} = T_{\text{period}} \cdot (1.0 - \rho_{\text{imu}}) \quad \text{(UWB ON: Full NA-AEKF UWB+IMU Fusion)}$$
3. **Macro-Step Horizon Determination (`compute_macro_horizon`)**:
   * **Fixed-$K$ Mode (`cycle_synced_k=False`)**: Executes a fixed number of micro-steps $K = \text{k\_steps}$ (default $200$ steps $= 1.0\,\text{s}$ at $\Delta t = 0.005\,\text{s}$).
   * **Cycle-Synchronized Mode (`cycle_synced_k=True`)**: Dynamically computes $K = \operatorname{round}(T_{\text{period}} / \Delta t)$ so that one RL decision spans one complete physical duty cycle.
4. **Micro-Step Loop Execution**:
   For each micro-step $k = 1, \dots, K$, the simulation advances by $\Delta t = 0.005\,\text{s}$. The filter checks its internal cycle clock $\tau_{\text{phase}} = t \bmod T_{\text{period}}$:
   * If $\tau_{\text{phase}} < T_{\text{imu}}$, UWB ranging is disabled ($\text{uwb\_window\_open} = \text{False}$), the tag consumes only $E_{\min}$ per step, and position is propagated via IMU dead-reckoning while covariance $\operatorname{tr}(\mathbf{P}_{\text{pos}})$ grows.
   * If $\tau_{\text{phase}} \ge T_{\text{imu}}$, UWB ranging is activated ($\text{uwb\_window\_open} = \text{True}$), the EKF inflates positional covariance on transition from dead-reckoning to rapidly lock onto fresh UWB ranges, and error & covariance contract.
5. **Observation & Reward Return**:
   The $K$ micro-step state dictionaries are passed to `ObservationExtractor.extract()` to produce $\mathbf{o}_{t+1} \in [-5.0, 5.0]^{16}$ and `MacroWindowStats`, which `DutyCycleRewardCalculator.compute()` uses to evaluate the scalar reward $R_t$.

---

## 3. Architecture 1: Soft Actor-Critic (`SACAgent`)

* **Source File**: [`pulse_rl/agents/sac_agent.py`](file:///c:/Users/tmoussa/Desktop/Irisa%20Job/PULSE%20project/pulse_rl/agents/sac_agent.py)
* **Paradigm**: Off-Policy, Maximum-Entropy Continuous Actor-Critic.
* **Action Domain**: Continuous 2D (`[DUTY_CYCLE_PERIOD, IMU_ONLY_PERCENTAGE]`).

### 3.1 Theoretical Rationale
Standard continuous RL algorithms often suffer from brittle hyperparameter sensitivity and premature convergence to suboptimal local minima (such as keeping UWB permanently active). **Soft Actor-Critic (SAC)** resolves this by augmenting the standard reward objective with an **entropy maximization term** $\alpha \mathcal{H}(\pi(\cdot|\mathbf{s}))$. This forces the Actor to explore diverse scheduling combinations while using **Twin Q-Critics** ($Q_{\phi_1}, Q_{\phi_2}$) to eliminate positive value bias.

### 3.2 Neural Network Layer Architecture (Actor & Twin Critics)

```mermaid
flowchart LR
    subgraph Input["Input State"]
        O["Observation o_t [Batch, 16]"]
    end

    subgraph Actor["SAC Actor Network (_SACActor)"]
        direction TB
        AL1["Linear(16 -> 128) + ReLU"]
        AL2["Linear(128 -> 128) + ReLU"]
        AM["Mean Head: Linear(128 -> 2)"]
        AS["Log-Std Head: Linear(128 -> 2) + Clamp[-5.0, 1.5]"]
        AR["Reparameterization: u = mu + sigma * eps"]
        AT["Squashing: a_norm = tanh(u) in [-1, 1]^2"]
        AP["Linear Scaling to Physical Bounds"]

        AL1 --> AL2
        AL2 --> AM & AS
        AM & AS --> AR --> AT --> AP
    end

    subgraph Critic["SAC Twin Critic Network (_TwinCritic)"]
        direction TB
        CAT["Concat[o_t (16), a_norm (2)] -> [Batch, 18]"]
        
        subgraph Q1["Critic 1 Stream (Q1)"]
            Q1L1["Linear(18 -> 128) + ReLU"] --> Q1L2["Linear(128 -> 128) + ReLU"] --> Q1L3["Linear(128 -> 1)"]
        end
        
        subgraph Q2["Critic 2 Stream (Q2)"]
            Q2L1["Linear(18 -> 128) + ReLU"] --> Q2L2["Linear(128 -> 128) + ReLU"] --> Q2L3["Linear(128 -> 1)"]
        end

        MIN["Pessimistic Bound: min(Q1, Q2)"]
        CAT --> Q1L1 & Q2L1
        Q1L3 & Q2L3 --> MIN
    end

    O --> AL1
    O --> CAT
    AT -->|"Normalized Action a_norm [Batch, 2]"| CAT
    MIN -.->|"Policy Gradient dQ/da"| AT
```

### 3.3 Layer-by-Layer Specification

#### A. Actor Network (`_SACActor`)
1. **Input Tensor**: Normalized state vector $\mathbf{o}_t \in \mathbb{R}^{B \times 16}$.
2. **Hidden Layer 1**: `nn.Linear(16, 128)` followed by `nn.ReLU()` $\to$ Output: $\mathbb{R}^{B \times 128}$.
3. **Hidden Layer 2**: `nn.Linear(128, 128)` followed by `nn.ReLU()` $\to$ Latent representation $\mathbf{h}_{\text{actor}} \in \mathbb{R}^{B \times 128}$.
4. **Parallel Gaussian Parameter Heads**:
   * **Mean Projection (`mean_layer`)**: `nn.Linear(128, 2)` $\to$ Outputs $\boldsymbol{\mu}(\mathbf{o}_t) \in \mathbb{R}^{B \times 2}$.
   * **Log-Variance Projection (`log_std_layer`)**: `nn.Linear(128, 2)` clamped to $[-5.0, 1.5]$, yielding state-dependent standard deviation $\boldsymbol{\sigma}(\mathbf{o}_t) = \exp(\log \boldsymbol{\sigma}) \in [0.0067, 4.48]^2$.
5. **Reparameterized Sampling & Squashing**:
   * Draws independent unit Gaussian noise $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_2)$ and computes pre-squashed sample $\mathbf{u} = \boldsymbol{\mu} + \boldsymbol{\sigma} \odot \boldsymbol{\epsilon}$ (or $\mathbf{u} = \boldsymbol{\mu}$ during deterministic evaluation).
   * Applies hyperbolic tangent squashing $\tilde{\mathbf{a}} = \tanh(\mathbf{u}) \in [-1.0, 1.0]^2$.
   * Computes exact log-density with Jacobian change-of-variables correction:
     $$\log \pi_\theta(\tilde{\mathbf{a}} | \mathbf{o}_t) = \sum_{i=1}^2 \Big( \log \mathcal{N}(u_i; \mu_i, \sigma_i) - \log(1 - \tanh^2(u_i) + 10^{-6}) \Big)$$
6. **Physical Action Transformation**:
   $$T_{\text{period}} = 0.5 + \frac{\tilde{a}_0 + 1.0}{2}(12.0 - 0.5), \qquad \rho_{\text{imu}} = \text{clip}\!\left(\frac{\tilde{a}_1 + 1.0}{2}, 0.0, 1.0\right)$$

#### B. Twin Critic Networks (`_TwinCritic`)
1. **Input Tensor**: Concatenated state-action vector $\mathbf{x}_u = [\mathbf{o}_t, \tilde{\mathbf{a}}_t] \in \mathbb{R}^{B \times 18}$.
2. **Dual Independent Q-Streams ($Q_{\phi_1}$ and $Q_{\phi_2}$)**:
   * **Layer 1**: `nn.Linear(18, 128)` + `nn.ReLU()` $\to$ $\mathbb{R}^{B \times 128}$.
   * **Layer 2**: `nn.Linear(128, 128)` + `nn.ReLU()` $\to$ $\mathbb{R}^{B \times 128}$.
   * **Output Layer**: `nn.Linear(128, 1)` $\to$ Scalar action-values $Q_{\phi_1}(\mathbf{o}_t, \tilde{\mathbf{a}}_t)$ and $Q_{\phi_2}(\mathbf{o}_t, \tilde{\mathbf{a}}_t)$.

### 3.4 SAC Interaction & Training Workflow

```mermaid
sequenceDiagram
    participant Env as PulseDutyCycleEnv
    participant Buf as ReplayBuffer (Cap: 20,000)
    participant Act as _SACActor
    participant Crit as _TwinCritic (Q1, Q2)
    participant Targ as Target _TwinCritic

    Note over Env, Act: Phase 1: Online Decision (Macro-Step Execution)
    Env->>Act: Send Observation o_t [1, 16]
    Act->>Act: Forward MLP -> (mu, sigma) -> Sample u -> tanh(u)
    Act->>Env: Execute Physical Action [T_period, rho_imu]
    Env->>Buf: Store Transition (o_t, a_norm, r_t, o_{t+1}, done)

    Note over Buf, Targ: Phase 2: Off-Policy Minibatch Optimization (Batch = 32)
    Buf->>Crit: Sample Batch (o, a, r, o', d)
    Act->>Targ: Sample Next Action a' ~ pi(o') & log_pi(a'|o')
    Targ->>Crit: Target y = r + gamma*(1-d)*(min(Q1'(o',a'), Q2'(o',a')) - alpha*log_pi)
    Crit->>Crit: Update phi_1, phi_2 via MSE(Q1, y) + MSE(Q2, y)
    Crit->>Act: Compute min(Q1(o, a_new), Q2(o, a_new))
    Act->>Act: Update theta to minimize (alpha * log_pi - min_Q)
    Act->>Act: Auto-Tune Entropy Temp alpha toward Target Entropy (-2.0)
    Crit->>Targ: Polyak Soft Update: phi_targ <- 0.99*phi_targ + 0.01*phi
```

---

## 4. Architecture 2: Proximal Policy Optimization (`PPOAgent`)

* **Source File**: [`pulse_rl/agents/ppo_agent.py`](file:///c:/Users/tmoussa/Desktop/Irisa%20Job/PULSE%20project/pulse_rl/agents/ppo_agent.py)
* **Paradigm**: On-Policy Clipped Surrogate Actor-Critic with Generalized Advantage Estimation (GAE).
* **Action Domain**: Dual-Mode — Supports both **Continuous** (`Box(2,)`) and **Discrete** (`Discrete(30)`).

### 4.1 Theoretical Rationale
In on-policy reinforcement learning, standard policy gradient updates can produce destructively large shifts in the action distribution if a single trajectory encounters an unusually high reward penalty (such as a sudden NLOS spike). **PPO** prevents policy collapse by constraining the probability ratio $\rho_t(\theta) = \frac{\pi_\theta(\mathbf{a}_t|\mathbf{o}_t)}{\pi_{\theta_{\text{old}}}(\mathbf{a}_t|\mathbf{o}_t)}$ within a trust-region interval $[1 - \epsilon, 1 + \epsilon]$. Furthermore, because PPO optimizes policy log-likelihoods directly without requiring action gradients from a Q-network, it seamlessly supports both **continuous Gaussian** and **discrete Categorical** action spaces.

### 4.2 Neural Network Layer Architecture (`_ActorCriticMLP`)

```mermaid
flowchart LR
    subgraph Input["Input State"]
        O["Observation o_t [Batch, 16]"]
    end

    subgraph ActorBranch["1. PPO Actor Branch (Policy pi_theta)"]
        direction TB
        AB1["Linear(16 -> 128) + Tanh"] --> AB2["Linear(128 -> 128) + Tanh"]
        
        subgraph ContHead["Continuous Mode Head"]
            CM["actor_mean: Linear(128 -> 2)"]
            CS["actor_log_std: Parameter(1, 2)"]
            CN["Normal(mean, std) -> Sample u -> tanh(u)"]
            CM & CS --> CN
        end
        
        subgraph DiscHead["Discrete Mode Head"]
            DL["actor_logits: Linear(128 -> 30)"]
            DC["Categorical(logits) -> Sample Index k"]
            DL --> DC
        end

        AB2 -->|"action_mode == continuous"| CM
        AB2 -->|"action_mode == discrete"| DL
    end

    subgraph CriticBranch["2. PPO Critic Branch (State Value V_phi)"]
        direction TB
        CB1["Linear(16 -> 128) + Tanh"] --> CB2["Linear(128 -> 128) + Tanh"] --> CB3["Linear(128 -> 1)"]
        CB3 --> VOUT["State Value V(o_t) [Batch]"]
    end

    O --> AB1
    O --> CB1
    VOUT -.->|"Computes GAE Advantage A_t"| ActorBranch
```

### 4.3 Layer-by-Layer Specification

Unlike SAC, which feeds the action into the Critic, PPO employs two **strictly decoupled MLPs** using smooth, zero-centered **`Tanh`** activations:

#### A. State-Value Critic Network (`self.critic`)
1. **Input**: Observation $\mathbf{o}_t \in \mathbb{R}^{B \times 16}$.
2. **Layer 1**: `nn.Linear(16, 128)` + `nn.Tanh()` $\to$ $\mathbb{R}^{B \times 128}$.
3. **Layer 2**: `nn.Linear(128, 128)` + `nn.Tanh()` $\to$ $\mathbb{R}^{B \times 128}$.
4. **Output Layer**: `nn.Linear(128, 1)` $\to$ Outputs scalar baseline prediction $V(\mathbf{o}_t) \in \mathbb{R}^{B}$, estimating expected future return from state $\mathbf{o}_t$.

#### B. Policy Actor Network (`self.actor_backbone` + Mode Head)
1. **Shared Actor Trunk**:
   * **Layer 1**: `nn.Linear(16, 128)` + `nn.Tanh()` $\to$ $\mathbb{R}^{B \times 128}$.
   * **Layer 2**: `nn.Linear(128, 128)` + `nn.Tanh()` $\to$ Latent policy features $\mathbf{f} \in \mathbb{R}^{B \times 128}$.
2. **Distribution Output Head**:
   * **Continuous Configuration**:
     * `actor_mean`: `nn.Linear(128, 2)` $\to$ $\boldsymbol{\mu}(\mathbf{o}_t) \in \mathbb{R}^{B \times 2}$.
     * `actor_log_std`: State-independent learnable parameter vector `nn.Parameter(torch.zeros(1, 2) - 0.5)` clamped to $[-1.6, 1.0]$.
     * Samples $\mathbf{u} \sim \mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\sigma})$, squashes via $\tanh(\mathbf{u})$, and scales to $[0.5, 12.0] \times [0.0, 1.0]$.
   * **Discrete Configuration**:
     * `actor_logits`: `nn.Linear(128, 30)` $\to$ Unnormalized logits over the $30$ schedule grid pairs, sampled via `Categorical(logits)`.

### 4.4 PPO Interaction & Training Workflow

```mermaid
sequenceDiagram
    participant Env as PulseDutyCycleEnv
    participant Act as PPO Actor Branch
    participant Crit as PPO Critic Branch
    participant Buf as On-Policy Rollout Buffer (N = 32)

    Note over Env, Buf: Phase 1: Trajectory Rollout Collection (32 Macro-Steps)
    loop Every Macro-Step t = 1 .. 32
        Env->>Act: Observation o_t
        Env->>Crit: Observation o_t
        Act->>Env: Sample Action a_t & Record Old Log-Prob log_pi_old(a_t|o_t)
        Crit->>Buf: Record Baseline Value Estimate V(o_t)
        Env->>Buf: Store (o_t, a_t, r_t, done_t, log_pi_old, V(o_t))
    end

    Note over Buf, Crit: Phase 2: GAE Advantage & Clipped Multi-Epoch Update (6 Epochs)
    Buf->>Crit: Bootstrap Final State V(o_33)
    Crit->>Buf: Compute TD Residuals delta_t & GAE Advantages A_t (gamma=0.98, lambda=0.95)
    loop For Epoch = 1 .. 6 (Minibatches of 32)
        Buf->>Act: Evaluate New Log-Prob log_pi_new(a_t|o_t) & Entropy H
        Buf->>Crit: Evaluate New State Value V_new(o_t)
        Act->>Act: Ratio rho_t = exp(log_pi_new - log_pi_old)
        Act->>Act: Clipped Policy Loss L_CLIP = -min(rho_t*A_t, clip(rho_t, 0.8, 1.2)*A_t)
        Crit->>Crit: Value Loss L_VF = 0.5 * (V_new(o_t) - Return_t)^2
        Act->>Crit: Joint Adam Step on (L_CLIP + 0.5*L_VF - 0.02*H)
    end
    Buf->>Buf: Clear Rollout Buffer
```

---

## 5. Architecture 3: Double Dueling Deep Q-Network (`DoubleDQNAgent`)

* **Source File**: [`pulse_rl/agents/dqn_agent.py`](file:///c:/Users/tmoussa/Desktop/Irisa%20Job/PULSE%20project/pulse_rl/agents/dqn_agent.py)
* **Paradigm**: Off-Policy Value-Based Reinforcement Learning with Dueling Streams.
* **Action Domain**: Discrete Grid Only (`Discrete(30)`).

### 5.1 Theoretical Rationale
In many localization states (for example, when the tag is completely stationary with `zupt_ratio = 1.0`, or when all anchors have clear LOS), the underlying state value $V(\mathbf{o}_t)$ is high regardless of subtle differences between candidate duty-cycle periods. The **Dueling Network Architecture** exploits this structural property by splitting the network into two separate streams after a shared feature trunk:
1. A **State-Value Stream $V(\mathbf{o}_t)$** (acting as an internal Critic) that learns the baseline quality of the physical situation.
2. An **Advantage Stream $A(\mathbf{o}_t, a)$** that isolates the relative benefit of choosing discrete schedule $a \in \{0, \dots, 29\}$.

Furthermore, **Double Q-Learning** decouples action selection (performed by the online network $Q_\theta$) from target evaluation (performed by the delayed target network $Q_{\theta^-}$), eliminating maximization bias caused by noisy UWB/NLOS transitions.

### 5.2 Neural Network Layer Architecture (`_DuelingQNet`)

```mermaid
flowchart LR
    subgraph Input["Input State"]
        O["Observation o_t [Batch, 16]"]
    end

    subgraph Trunk["Shared Feature Trunk (self.feature)"]
        TL1["Linear(16 -> 128) + ReLU"] --> TL2["Linear(128 -> 128) + ReLU"]
    end

    subgraph Streams["Decoupled Dueling Streams"]
        direction TB
        subgraph ValStream["1. State-Value Stream V(s) (Critic Role)"]
            VL1["Linear(128 -> 64) + ReLU"] --> VL2["Linear(64 -> 1)"]
        end
        
        subgraph AdvStream["2. Advantage Stream A(s, a) (Action Role)"]
            AL1["Linear(128 -> 64) + ReLU"] --> AL2["Linear(64 -> 30)"]
        end
    end

    subgraph Aggregation["Dueling Recombination & Selection"]
        COMB["Q(s, a) = V(s) + (A(s, a) - mean_a'(A(s, a')))"]
        ARG["Epsilon-Greedy / Argmax_a Q(s, a) -> Index k in {0..29}"]
        GRID["Grid Lookup -> [T_period, rho_imu]"]
        COMB --> ARG --> GRID
    end

    O --> TL1
    TL2 -->|"Latent Features [Batch, 128]"| VL1 & AL1
    VL2 -->|"V(s) [Batch, 1]"| COMB
    AL2 -->|"A(s, a) [Batch, 30]"| COMB
```

### 5.3 Layer-by-Layer Specification

1. **Shared Feature Extractor (`self.feature`)**:
   * **Input**: Observation vector $\mathbf{o}_t \in \mathbb{R}^{B \times 16}$.
   * **Layer 1**: `nn.Linear(16, 128)` + `nn.ReLU()` $\to$ $\mathbb{R}^{B \times 128}$.
   * **Layer 2**: `nn.Linear(128, 128)` + `nn.ReLU()` $\to$ Shared representation $\mathbf{f} \in \mathbb{R}^{B \times 128}$.
2. **State-Value Stream (`self.value_stream`)**:
   * **Layer 3a**: `nn.Linear(128, 64)` + `nn.ReLU()` $\to$ $\mathbb{R}^{B \times 64}$.
   * **Layer 4a**: `nn.Linear(64, 1)` $\to$ Scalar state value $V(\mathbf{o}_t) \in \mathbb{R}^{B \times 1}$.
3. **Action-Advantage Stream (`self.adv_stream`)**:
   * **Layer 3b**: `nn.Linear(128, 64)` + `nn.ReLU()` $\to$ $\mathbb{R}^{B \times 64}$.
   * **Layer 4b**: `nn.Linear(64, 30)` $\to$ Advantage vector $A(\mathbf{o}_t, a) \in \mathbb{R}^{B \times 30}$.
4. **Identifiable Aggregation Layer**:
   $$Q_\theta(\mathbf{o}_t, a) = V_\theta(\mathbf{o}_t) + \left( A_\theta(\mathbf{o}_t, a) - \frac{1}{30}\sum_{a'=0}^{29} A_\theta(\mathbf{o}_t, a') \right)$$

### 5.4 Double DQN Interaction & Training Workflow

```mermaid
sequenceDiagram
    participant Env as PulseDutyCycleEnv
    participant QNet as Online _DuelingQNet (theta)
    participant TNet as Target _DuelingQNet (theta^-)
    participant Buf as ReplayBuffer (Cap: 15,000)

    Note over Env, QNet: Phase 1: Epsilon-Greedy Decision Making
    Env->>QNet: Observation o_t [1, 16]
    QNet->>QNet: Compute V(o_t) & A(o_t, a) -> Combine into 30 Q-Values
    QNet->>Env: With prob eps pick random k; else k = argmax_a Q(o_t, a)
    Env->>Env: Decode k -> (period_grid[k//5], pct_grid[k%5])
    Env->>Buf: Store Transition (o_t, k, r_t, o_{t+1}, done)

    Note over QNet, Buf: Phase 2: Double-Q Temporal Difference Update (Batch = 32)
    Buf->>QNet: Sample Batch (o, k, r, o', d)
    QNet->>QNet: 1. Action Selection: a* = argmax_{a'} Q_theta(o', a')
    QNet->>TNet: Pass Best Action Indices a*
    TNet->>QNet: 2. Action Evaluation: Q_{theta^-}(o', a*)
    QNet->>QNet: Compute Target y = r + gamma*(1-d)*Q_{theta^-}(o', a*)
    QNet->>QNet: Minimize Huber Loss SmoothL1(Q_theta(o, k), y) + Grad Clip (1.0)
    QNet->>TNet: Soft Polyak Sync: theta^- <- 0.98*theta^- + 0.02*theta
```

---

## 6. Architecture 4: Recurrent GRU Actor-Critic (`RecurrentGRUAgent`)

* **Source File**: [`pulse_rl/agents/custom_template.py`](file:///c:/Users/tmoussa/Desktop/Irisa%20Job/PULSE%20project/pulse_rl/agents/custom_template.py)
* **Paradigm**: On-Policy Sequential **Advantage Actor-Critic (A2C)** with Backpropagation Through Time (BPTT). *(Note: Although referenced as a recurrent template, it optimizes the direct unclipped A2C objective rather than the multi-epoch clipped PPO objective).*
* **Action Domain**: Continuous 2D (readily extensible to Discrete via a `Categorical` head).

### 6.1 Theoretical Rationale: Addressing Partial Observability (POMDP)
In inertial navigation, dead-reckoning drift and gyroscope bias evolve cumulatively over multiple macro-steps. A single instantaneous observation $\mathbf{o}_t$ does not fully capture the historical trajectory context (e.g., whether the agent has been gradually accelerating through a long corridor or oscillating in a localized area). By embedding a **Gated Recurrent Unit (`nn.GRUCell`)** between the feature encoder and the Actor-Critic heads, the network maintains a persistent latent memory vector $\mathbf{h}_t \in \mathbb{R}^{64}$ across macro-steps, turning a Partially Observable Markov Decision Process (POMDP) into a history-conditioned policy $\pi_\theta(\mathbf{a}_t | \mathbf{o}_t, \mathbf{h}_{t-1})$.

### 6.2 Neural Network Layer Architecture (`_GRUActorCritic`)

```mermaid
flowchart LR
    subgraph Inputs["Step t Inputs"]
        O["Observation o_t [1, 16]"]
        HPREV["Previous Hidden State h_{t-1} [1, 64]"]
    end

    subgraph Encoder["1. Normalized Feature Encoder"]
        EL1["Linear(16 -> 64)"] --> EL2["LayerNorm(64)"] --> EL3["SiLU (Swish) Activation"]
    end

    subgraph Memory["2. Temporal Recurrent Core"]
        GRU["GRUCell(input_size=64, hidden_size=64)"]
        HNEXT["Updated Hidden State h_t [1, 64]"]
        GRU --> HNEXT
    end

    subgraph Heads["3. Actor & Critic Output Heads"]
        direction TB
        subgraph ActHead["Actor Head (Policy)"]
            AM["actor_mean: Linear(64 -> 2)"]
            AS["actor_log_std: Parameter(1, 2)"]
            AN["Normal(mean, std) -> Sample u_t -> tanh(u_t)"]
            AM & AS --> AN
        end
        
        subgraph CritHead["Critic Head (Value)"]
            CV["critic: Linear(64 -> 1)"]
            VOUT["History-Conditioned Value V(h_t)"]
            CV --> VOUT
        end
    end

    O --> EL1
    EL3 -->|"Encoded Vector x_t [1, 64]"| GRU
    HPREV -->|"Recurrent Memory"| GRU
    HNEXT --> AM & CV
    HNEXT -.->|"Recurrent Feedback to Step t+1"| HPREV
```

### 6.3 Layer-by-Layer Specification

1. **Normalized Feature Encoder (`self.encoder`)**:
   * **Input**: Observation $\mathbf{o}_t \in \mathbb{R}^{1 \times 16}$.
   * **Linear Layer**: `nn.Linear(16, 64)` $\to$ $\mathbb{R}^{1 \times 64}$.
   * **Layer Normalization**: `nn.LayerNorm(64)` stabilizes activation magnitudes before entering the recurrent gates, preventing vanishing or exploding gradients over time.
   * **Nonlinear Activation**: `nn.SiLU()` ($x \cdot \sigma(x)$) $\to$ Encoded feature vector $\mathbf{x}_t \in \mathbb{R}^{1 \times 64}$.
2. **Gated Recurrent Unit (`self.gru`)**:
   * **Inputs**: Current encoded feature $\mathbf{x}_t \in \mathbb{R}^{1 \times 64}$ and prior recurrent state $\mathbf{h}_{t-1} \in \mathbb{R}^{1 \times 64}$ (initialized to $\mathbf{0}$ at episode start).
   * **Internal Gate Dynamics**:
     $$\mathbf{r}_t = \sigma(\mathbf{W}_{ir}\mathbf{x}_t + \mathbf{W}_{hr}\mathbf{h}_{t-1}), \qquad \mathbf{z}_t = \sigma(\mathbf{W}_{iz}\mathbf{x}_t + \mathbf{W}_{hz}\mathbf{h}_{t-1})$$
     $$\mathbf{n}_t = \tanh(\mathbf{W}_{in}\mathbf{x}_t + \mathbf{r}_t \odot \mathbf{W}_{hn}\mathbf{h}_{t-1}), \qquad \mathbf{h}_t = (1 - \mathbf{z}_t) \odot \mathbf{n}_t + \mathbf{z}_t \odot \mathbf{h}_{t-1}$$
3. **Critic Readout Head (`self.critic`)**:
   * **Operation**: `nn.Linear(64, 1)` projecting $\mathbf{h}_t$ directly to scalar value estimate $V(\mathbf{h}_t) \in \mathbb{R}$.
4. **Actor Readout Head (`self.actor_mean` & `self.actor_log_std`)**:
   * **Operation**: `nn.Linear(64, 2)` projecting $\mathbf{h}_t$ to $\boldsymbol{\mu}(\mathbf{h}_t) \in \mathbb{R}^{1 \times 2}$, paired with learnable log-standard deviation `nn.Parameter(torch.zeros(1, 2) - 0.5)` clamped to $[-3.0, 1.0]$.
   * Samples $\mathbf{u}_t \sim \mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\sigma})$, squashes via $\tanh(\mathbf{u}_t)$, and maps to $[T_{\text{period}}, \rho_{\text{imu}}]$.

### 6.4 Recurrent GRU Interaction & BPTT Training Workflow

```mermaid
sequenceDiagram
    participant Env as PulseDutyCycleEnv
    participant Enc as Encoder + GRUCell
    participant Heads as Actor & Critic Heads
    participant Traj as Sequential Trajectory Buffer (T = 16)

    Note over Env, Traj: Phase 1: Sequential Online Inference (Maintaining Hidden State h_t)
    loop For Step t = 1 .. 16
        Env->>Enc: Observation o_t [1, 16] + Detached Memory h_{t-1}
        Enc->>Enc: x_t = SiLU(LayerNorm(Linear(o_t))) -> h_t = GRUCell(x_t, h_{t-1})
        Enc->>Heads: Pass Updated Hidden State h_t [1, 64]
        Heads->>Env: Sample u_t ~ Normal(mu(h_t), sigma) -> Scale tanh(u_t) to [T_period, rho_imu]
        Env->>Traj: Append (o_t, u_t, r_t, done_t)
        Note right of Enc: If done_t == True, Reset h_t = 0
    end

    Note over Enc, Traj: Phase 2: Backpropagation Through Time (BPTT) & A2C Update
    Traj->>Enc: Replay Sequence o_{1:16} starting from h_0 = 0 (With Gradients Enabled)
    Enc->>Heads: Recompute Full Sequence of h_{1:16}, log_pi(u_t|h_t), V(h_t), Entropy H_t
    Heads->>Heads: Compute Discounted Returns R_t & Normalized Advantages A_t = R_t - V(h_t)
    Heads->>Enc: Backpropagate Total Loss: L = -(log_pi * A_t) + 0.25*(V(h_t) - R_t)^2 - 0.01*H_t
    Enc->>Enc: Clip Gradients (max_norm = 0.5) & Run Adam Step
    Traj->>Traj: Clear Trajectory Buffer
```

---

## 7. Multi-Objective Reward Engineering (`DutyCycleRewardCalculator`)

To guide the Critic networks and drive policy updates across all four architectures, `DutyCycleRewardCalculator` (`pulse_rl/rewards.py`) computes a scalar multi-objective reward $R_t$ at the conclusion of each macro-step window of $K$ physical micro-steps.

### 7.1 Normalized Window Energy Calculation ($\eta_{\text{energy}}$, $E_{\min}$, and $E_{\max}$)

Over each macro-step window of $K$ micro-steps, battery depletion is evaluated directly from **integrated energy (in $\mu\text{J}$)**:
- **Agent Consumed Energy ($E_{\text{agent}}$ / `window_energy_agent_uJ`)**:
  $$E_{\text{agent}} = \sum_{k=1}^K E_{\text{step}, k} \quad (\mu\text{J})$$
- **Maximum Reference Energy ($E_{\max} = E_{\text{ref, UWB}}$ / `window_energy_ref_uwb_uJ`)**: The maximum energy consumed over the $K$ steps when both the UWB transceiver and the IMU are kept **continuously active** ($100\%$ UWB+IMU fusion at every tick, $\rho_{\text{imu}} = 0.0$).
- **Minimum Reference Energy ($E_{\min} = E_{\text{ref, IMU}}$ / `window_energy_ref_imu_uJ`)**: The minimum baseline energy consumed over the $K$ steps when the UWB transceiver is kept **permanently OFF in sleep mode** and only the IMU is running ($100\%$ IMU-only dead-reckoning at every tick, $\rho_{\text{imu}} = 1.0$).

The **Normalized Energy Saved ($\eta_{\text{energy}} \in [0.0, 1.0]$)** is computed as:
$$\eta_{\text{energy}} = \text{clip}\!\left(\frac{E_{\max} - E_{\text{agent}}}{\max(E_{\max} - E_{\min},\, 10^{-6})},\; 0.0,\; 1.0\right)$$
and the net percentage of energy saved relative to continuous UWB ranging is:
$$\text{Energy Saved } (\%) = \max\!\left(0.0,\; \left(1.0 - \frac{E_{\text{agent}}}{E_{\max}}\right) \times 100\right)$$

---

### 7.2 Version 4: Dynamic Context-Tracking + Anti-Stagnation (`v4_dynamic_adaptive` — Default / Recommended)

Formulated in `_compute_v4_dynamic_adaptive` (`pulse_rl/rewards.py`), this formulation eliminates **Static Policy Collapse** (where an agent freezes on a single safe average action) while actively driving the agent to operate in high energy-conservation schedules ($\rho_{\text{imu}} \ge 0.50$).


The total reward is the summation of six decoupled terms:
$$R_t = R_{\text{perf}} + R_{\text{imu\_push}} + R_{\text{stagnation}} + R_{\text{hist\_low\_imu}}$$

#### 1. Multiplicative Performance Term ($R_{\text{perf}}$)
Couples energy conservation with tracking accuracy through a nonlinear quadratic accuracy gate:
$$R_{\text{perf}} = 0.30 \cdot \text{gate}_{\text{acc}} + w_{\text{energy}} \cdot \left(\eta_{\text{energy}}^{1.3}\right) \cdot \text{gate}_{\text{acc}} \quad (w_{\text{energy}} = 1.0)$$
$$\text{gate}_{\text{acc}} = \max\left(0.0,\; 1.0 - e_{\text{comp}}^2\right) \in [0.0, 1.0]$$
$$e_{\text{comp}} = w_{\text{mae}} \frac{\text{MAE}}{e_{\text{ref}}} + w_{\text{rmse}} \frac{\text{RMSE}}{e_{\text{ref}}} \quad (w_{\text{mae}} = 0.5,\; w_{\text{rmse}} = 0.5,\; e_{\text{ref}} = 0.35\,\text{m})$$
- When tracking error is well below $e_{\text{ref}}$ ($e_{\text{comp}} \ll 1$), $\text{gate}_{\text{acc}} \approx 1.0$, awarding full credit for energy conservation $\eta_{\text{energy}}^{1.3}$.
- When tracking error approaches $e_{\text{ref}}$ ($e_{\text{comp}} \to 1.0$), $\text{gate}_{\text{acc}} \to 0$, shutting off all energy rewards and forcing the policy to reactivate UWB ranging.

#### 2. High-IMU Duty Incentive & Low-IMU Penalty ($R_{\text{imu\_push}}$)
Directly shapes the action distribution toward high-sleep regimes:
$$R_{\text{imu\_push}} = \begin{cases} +w_{\text{high\_imu}} \cdot (\rho_{\text{imu}} - 0.50) \cdot \text{gate}_{\text{acc}}, & \text{if } \rho_{\text{imu}} \ge 0.50 \quad (w_{\text{high\_imu}} = 0.60) \\ -w_{\text{low\_imu}} \cdot (0.50 - \rho_{\text{imu}}), & \text{if } \rho_{\text{imu}} < 0.50 \quad (w_{\text{low\_imu}} = 0.80) \end{cases}$$
- **When $\rho_{\text{imu}} \ge 0.50$**: The agent earns an energy-conservation bonus proportional to the sleep fraction, conditionally gated by localization accuracy.
- **When $\rho_{\text{imu}} < 0.50$**: The agent receives a direct linear penalty for needlessly burning battery power on excessive UWB transmission.

#### 3. Sliding Window Anti-Stagnation Penalty ($R_{\text{stagnation}}$)
Prevents the agent from learning a trivial fixed schedule by tracking a sliding history window $\mathcal{H}_W$ of the last $W = 6$ macro-step actions $(T_{\text{norm}}, \rho_{\text{imu}})$. When $|\mathcal{H}_W| \ge 4$, the multi-dimensional action spread is computed:
$$\sigma_{\text{act}} = \frac{1}{2}\left(\text{std}(T_{\text{norm}}) + \text{std}(\rho_{\text{imu}})\right)$$
If $\sigma_{\text{act}} < \sigma_{\min} = 0.045$, a quadratic stagnation penalty is triggered:
$$R_{\text{stagnation}} = -w_{\text{stagnation}} \cdot \mu_{\text{lazy}} \cdot \left(1.0 - \frac{\sigma_{\text{act}}}{\sigma_{\min}}\right)^2 \quad (w_{\text{stagnation}} = 0.75)$$
where $\mu_{\text{lazy}}$ is an adaptive penalty multiplier based on the mean historical IMU percentage $\bar{\rho}_{\text{window}}$:
$$\mu_{\text{lazy}} = \begin{cases} 2.0, & \text{if } \bar{\rho}_{\text{window}} < 0.55 \text{ (heavily punishes freezing on low sleep)} \\ 1.5, & \text{if } 0.55 \le \bar{\rho}_{\text{window}} \le 0.70 \\ 1.0, & \text{otherwise} \end{cases}$$

#### 4. History Window Low-IMU Habit Penalty ($R_{\text{hist\_low\_imu}}$)
If the rolling average of the IMU percentage across the 6-step history falls below $0.50$:
$$R_{\text{hist\_low\_imu}} = -w_{\text{hist\_low}} \cdot (0.50 - \bar{\rho}_{\text{window}}) \quad (w_{\text{hist\_low}} = 0.70)$$

---

### 7.3 Other Selectable Reward Formulations

| Formulation Name | Formula for Total Reward $R_t$ | Key Characteristics |
| :--- | :--- | :--- |
| **`v3_gated_context`** | $R_t = R_{\text{perf}} + R_{\text{context}} + R_{\text{violation}} + R_{\text{smooth}}$ | Uses multiplicative gate $0.3\text{gate}_{\text{acc}} + w_E(\eta_{\text{energy}}^{1.2})\text{gate}_{\text{acc}}$, ZUPT/turn penalties ($R_{\text{zupt\_waste}} = -0.4\text{zupt}(1-\rho)$, $R_{\text{turn\_risk}} = -0.3\omega_z\rho^2$), soft-plus quadratic barrier $-4.0(\text{excess} + \text{excess}^2)$, and quadratic smoothness $-0.10[(\frac{\Delta T}{T_{\max}})^2 + (\Delta \rho)^2]$. |
| **`v2_normalized_additive`** | $R_t = w_{\text{energy}}\eta_{\text{energy}} + w_{\text{acc}}\max(0, 1 - e_{\text{comp}}) - w_{\text{viol}}[\max(0, e_{\text{comp}} - 1)]^2 + R_{\text{smooth}}$ | Additive balance of normalized energy $\eta_{\text{energy}} \in [0, 1]$ and linear tracking score $\max(0, 1 - e_{\text{comp}})$ with a quadratic threshold violation barrier. |
| **`v1_linear_legacy`** | $R_t = -w_{\text{acc}}\bar{e} - w_{\text{energy}}\left(\frac{E_{\text{agent}}}{E_{\text{ref, UWB}}}\right) - w_{\text{viol}}[\max(0, \bar{e} - e_{\text{ref}})]^2 + \delta_{\text{bonus}}\mathbb{I}(\bar{e} \le e_{\text{ref}}) + R_{\text{smooth}}$ | Linear penalty on raw Euclidean error ($\text{m}$) and normalized energy consumption ratio plus discrete threshold bonus $\delta_{\text{bonus}}$. |

---

### 7.4 Telemetry Breakdown Returned in `info["reward_breakdown"]`

At every step, `DutyCycleRewardCalculator` exports an extensive telemetry dictionary accessible by external loggers and the Qt GUI:

```json
{
  "reward_total": 0.842,
  "reward_performance": 0.621,
  "reward_energy": 0.385,
  "reward_accuracy": 0.236,
  "reward_context": 0.180,
  "reward_zupt_waste": 0.0,
  "reward_turn_risk": -0.012,
  "reward_imu_push": 0.114,
  "reward_hist_low_imu": 0.0,
  "reward_stagnation": 0.0,
  "reward_violation": 0.0,
  "reward_smoothness": 0.0,
  "acc_gate": 0.885,
  "kin_intensity": 0.120,
  "target_imu_pct": 0.896,
  "target_period_norm": 0.673,
  "mean_hist_imu": 0.740,
  "normalized_energy_saved": 0.715,
  "composite_error_norm": 0.339,
  "mean_error_m": 0.108,
  "rmse_error_m": 0.129,
  "mean_power_mW": 48.5,
  "ref_uwb_imu_power_mW": 152.0,
  "ref_imu_only_power_mW": 19.8,
  "power_saved_percent": 71.5,
  "uwb_active_ratio": 0.26,
  "zupt_ratio": 0.0,
  "gyro_z_abs_mean_norm": 0.08
}
```

---

## 8. Comprehensive Architectural Comparison Matrix

| Architectural Dimension | **Soft Actor-Critic (`SAC`)** | **Proximal Policy Opt. (`PPO`)** | **Double Dueling DQN (`DoubleDQN`)** | **Recurrent GRU (`RecurrentGRU`)** |
| :--- | :--- | :--- | :--- | :--- |
| **RL Paradigm** | Off-Policy Max-Entropy Actor-Critic | On-Policy Clipped Actor-Critic | Off-Policy Value-Based Dueling Q-Learning | On-Policy Recurrent A2C (BPTT) |
| **Action Space** | **Continuous Only** (`Box(2,)`) | **Continuous (`Box(2,)`) & Discrete (`30`)** | **Discrete Grid Only** (`Discrete(30)`) | **Continuous** (`Box(2,)`, adaptable to Discrete) |
| **State Input** | $\mathbf{o}_t \in \mathbb{R}^{16}$ | $\mathbf{o}_t \in \mathbb{R}^{16}$ | $\mathbf{o}_t \in \mathbb{R}^{16}$ | $\mathbf{o}_t \in \mathbb{R}^{16}$ + Hidden Memory $\mathbf{h}_{t-1} \in \mathbb{R}^{64}$ |
| **Actor / Policy Layers** | `16 -> 128 -> 128` (`ReLU`) $\to$ Dual Linear Heads ($\boldsymbol{\mu}, \log\boldsymbol{\sigma}$) | `16 -> 128 -> 128` (`Tanh`) $\to$ Gaussian Head or $30$-Logit Head | *Advantage Stream*: Shared `16->128->128` $\to$ `64 -> 30` (`ReLU`) | `16 -> 64` (`LayerNorm`+`SiLU`) $\to$ `GRUCell(64,64)` $\to$ Linear($2$) |
| **Critic / Value Layers** | **Twin State-Action Critics** $Q_1, Q_2$: `18 -> 128 -> 128 -> 1` (`ReLU`) | **Decoupled State Critic** $V(s)$: `16 -> 128 -> 128 -> 1` (`Tanh`) | *State-Value Stream* $V(s)$: Shared `16->128->128` $\to$ `64 -> 1` (`ReLU`) | **Shared Memory Readout** $V(\mathbf{h}_t)$: `Linear(64 -> 1)` |
| **Critic Role in Training** | Computes $\min(Q_1, Q_2)$ to directly provide action gradients $\nabla_a Q$ to Actor | Computes baseline $V(s)$ for GAE advantage $\hat{A}_t$ | Anchors baseline state value $V(s)$ inside $Q(s,a) = V + (A - \bar{A})$ | Computes history-aware baseline $V(\mathbf{h}_t)$ for sequence advantage |
| **Experience Storage** | Replay Buffer ($20,000$ transitions) | Rollout Buffer ($32$ steps, $6$ epochs) | Replay Buffer ($15,000$ transitions) | Sequential Trajectory Buffer ($16$ steps, $1$ pass) |
| **Primary Strength in PULSE** | Highest sample efficiency & smooth continuous timer optimization | Highest training stability & supports both discrete and continuous modes | Direct mapping to microcontroller lookup tables; zero overestimation bias | Captures multi-step temporal IMU drift & non-Markovian trajectory history |
