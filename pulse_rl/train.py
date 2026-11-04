"""
CLI & Subprocess Entry Point for PULSE Duty-Cycle RL Training (`pulse_rl.train`).

Can be launched either:
  1. Directly by the user from a terminal:
       ``python -m pulse_rl.train --agent PPO --mode tcp --port 5555 --k-steps 200 --episodes 50``
  2. Automatically as a managed background process by ``AITrainingWindow``.

Streams live JSON progress lines prefixed with ``[PULSE_RL]`` to stdout so the
training window (or user terminal) can monitor episode rewards, accuracy, power
savings, and selected ``(DUTY_CYCLE_PERIOD, IMU_ONLY_PORCENTAGE)`` schedules.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import signal
import sys
import time
from typing import Any, Dict, List, Optional

from pulse_rl.env import PulseDutyCycleEnv
from pulse_rl.rewards import RewardWeights
from pulse_rl.agents import create_agent, get_agent_class, list_registered_agents


# ── CSV training logs (written to disk after every macro-step / episode so that
#    reward & energy history is never held in RAM and survives crashes/restarts) ──
MACRO_FIELDS = [
    "episode", "macro_step", "global_step", "sim_time_total_s",
    "duty_cycle_period", "imu_only_percentage",
    "reward", "reward_performance", "reward_accuracy", "reward_violation", "reward_energy",
    "reward_smoothness", "reward_context", "reward_zupt_waste", "reward_turn_risk",
    "reward_stagnation", "kin_intensity", "acc_gate",
    "cumulative_reward_episode", "cumulative_reward_total",
    "mean_error_m", "rmse_error_m", "normalized_energy_saved", "mean_power_mW", "power_saved_percent",
    "energy_agent_total_mJ", "energy_ref_uwb_total_mJ", "energy_ref_imu_total_mJ",
]
EPISODE_FIELDS = [
    "episode", "episode_reward", "cumulative_reward_total",
    "mean_error_m", "rmse_error_m", "mean_power_mW", "mean_power_saved_percent",
    "mean_period_s", "mean_imu_only_pct", "sim_time_total_s",
    "energy_agent_total_mJ", "energy_ref_uwb_total_mJ", "energy_ref_imu_total_mJ",
    "elapsed_s", "timestamp",
]


def _append_csv_row(path: str, fields: List[str], row: Dict[str, Any]) -> None:
    is_new = (not os.path.isfile(path)) or os.path.getsize(path) == 0
    with open(path, "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def _read_last_csv_row(path: str) -> Optional[Dict[str, str]]:
    if not os.path.isfile(path):
        return None
    last: Optional[Dict[str, str]] = None
    with open(path, "r", newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            last = row
    return last


def _sanitize_run_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.\-]+", "_", name.strip()) or "run"


def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train or evaluate a PULSE Duty-Cycle RL agent."
    )
    parser.add_argument(
        "--agent",
        default="PPO",
        help=f"Registered agent name ({', '.join(list_registered_agents())})",
    )
    parser.add_argument(
        "--mode",
        choices=("tcp", "engine"),
        default="tcp",
        help="Backend mode: 'tcp' connects to PULSE AIGymServer; 'engine' runs in-process.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="TCP server host")
    parser.add_argument("--port", type=int, default=5555, help="TCP server port")
    parser.add_argument(
        "--action-mode",
        choices=("continuous", "discrete"),
        default="continuous",
        help="Action space mode ('continuous' 2D box or 'discrete' grid)",
    )
    parser.add_argument(
        "--k-steps",
        type=int,
        default=200,
        help="Number of micro-steps per RL macro-step decision (K)",
    )
    parser.add_argument(
        "--cycle-synced-k",
        action="store_true",
        help="Dynamic K = round(DUTY_CYCLE_PERIOD / dt) instead of fixed K",
    )
    parser.add_argument(
        "--max-macro-steps",
        type=int,
        default=40,
        help="Number of macro-steps per episode",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=100,
        help="Total training/evaluation episodes",
    )
    parser.add_argument("--period-min", type=float, default=0.5, help="Min DUTY_CYCLE_PERIOD (s)")
    parser.add_argument("--period-max", type=float, default=12.0, help="Max DUTY_CYCLE_PERIOD (s)")
    parser.add_argument(
        "--reward-type",
        choices=(
            "v4_dynamic_adaptive",
            "v3_gated_context",
            "v2_normalized_additive",
            "v1_linear_legacy",
            "v4",
            "v3",
            "v2",
            "v1",
        ),
        default="v4_dynamic_adaptive",
        help="Reward formulation: 'v4_dynamic_adaptive' (default), 'v3_gated_context', 'v2_normalized_additive', or 'v1_linear_legacy'",
    )
    parser.add_argument("--alpha-error", type=float, default=2.0, help="Reward weight on error")
    parser.add_argument("--beta-energy", type=float, default=1.0, help="Reward weight on power")
    parser.add_argument("--error-target", type=float, default=0.35, help="Target RMSE threshold (m)")
    parser.add_argument("--lr", type=float, default=3e-4, help="Optimizer learning rate")
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Run deterministic evaluation without gradient updates",
    )
    parser.add_argument(
        "--load-checkpoint",
        default=None,
        help="Path to load model checkpoint before running",
    )
    parser.add_argument(
        "--save-dir",
        default=os.path.join("runs", "rl_checkpoints"),
        help="Directory to save model checkpoints",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Name of the CSV training log (default: <agent>_<timestamp>). "
        "Re-using an existing name resumes its cumulative reward/energy totals.",
    )
    parser.add_argument(
        "--log-dir",
        default=None,
        help="Directory for CSV training logs (default: <save-dir>/logs)",
    )
    return parser.parse_args(argv)


def run_training(args: argparse.Namespace) -> int:
    stop_requested = False

    def _on_sig(signum, frame):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, _on_sig)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _on_sig)

    agent_cls = get_agent_class(args.agent)
    action_mode = args.action_mode
    if action_mode == "continuous" and not getattr(agent_cls, "SUPPORTS_CONTINUOUS", True):
        action_mode = "discrete"
    elif action_mode == "discrete" and not getattr(agent_cls, "SUPPORTS_DISCRETE", True):
        action_mode = "continuous"

    reward_weights = RewardWeights(
        reward_type=args.reward_type,
        alpha_error=args.alpha_error,
        beta_energy=args.beta_energy,
        error_target_m=args.error_target,
        period_max_s=args.period_max,
        period_min_s=args.period_min,
    )

    env = PulseDutyCycleEnv(
        mode=args.mode,
        host=args.host,
        port=args.port,
        k_steps=args.k_steps,
        cycle_synced_k=args.cycle_synced_k,
        max_macro_steps=args.max_macro_steps,
        action_mode=action_mode,
        period_bounds=(args.period_min, args.period_max),
        reward_weights=reward_weights,
    )

    agent = create_agent(
        args.agent,
        obs_dim=env.extractor.OBSERVATION_DIM,
        action_mode=action_mode,
        period_bounds=(args.period_min, args.period_max),
        num_discrete_actions=len(env.discrete_action_table),
        lr=args.lr,
    )

    if args.load_checkpoint and os.path.isfile(args.load_checkpoint):
        agent.load(args.load_checkpoint)
        print(
            f"[PULSE_RL] {json.dumps({'event': 'loaded_checkpoint', 'path': args.load_checkpoint})}",
            flush=True,
        )

    os.makedirs(args.save_dir, exist_ok=True)
    best_reward = float("-inf")

    # ── CSV logging setup & resume of cumulative totals across ALL episodes ──
    run_name = _sanitize_run_name(
        args.run_name or f"{args.agent}_{time.strftime('%Y%m%d_%H%M%S')}"
    )
    log_dir = args.log_dir or os.path.join(args.save_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)
    macro_csv = os.path.join(log_dir, f"{run_name}_macro.csv")
    episode_csv = os.path.join(log_dir, f"{run_name}_episodes.csv")

    ep_offset = 0
    global_step = 0
    cum_reward_total = 0.0
    sim_time_total = 0.0
    energy_off = {"agent": 0.0, "uwb": 0.0, "imu": 0.0}  # mJ from finished episodes
    resume_row = _read_last_csv_row(macro_csv)
    if resume_row:
        try:
            ep_offset = int(float(resume_row["episode"]))
            global_step = int(float(resume_row["global_step"]))
            cum_reward_total = float(resume_row["cumulative_reward_total"])
            sim_time_total = float(resume_row["sim_time_total_s"])
            energy_off["agent"] = float(resume_row["energy_agent_total_mJ"])
            energy_off["uwb"] = float(resume_row["energy_ref_uwb_total_mJ"])
            energy_off["imu"] = float(resume_row["energy_ref_imu_total_mJ"])
        except (KeyError, ValueError):
            pass
    print(
        "[PULSE_RL] "
        + json.dumps({
            "event": "run_started",
            "run_name": run_name,
            "reward_type": reward_weights.reward_type,
            "macro_csv": macro_csv,
            "episode_csv": episode_csv,
            "resumed": bool(resume_row),
            "episode_offset": ep_offset,
            "cumulative_reward_total": round(cum_reward_total, 4),
        }),
        flush=True,
    )

    try:
        for ep in range(1, args.episodes + 1):
            if stop_requested:
                break
            obs, reset_info = env.reset()
            global_ep = ep_offset + ep
            ep_e_agent = ep_e_uwb = ep_e_imu = 0.0  # episode-local cumulative energy (mJ)
            ep_reward = 0.0
            ep_errors: List[float] = []
            ep_rmses: List[float] = []
            ep_powers: List[float] = []
            ep_saved: List[float] = []
            ep_periods: List[float] = []
            ep_imu_pcts: List[float] = []
            t0 = time.time()

            for m_step in range(1, args.max_macro_steps + 1):
                if stop_requested:
                    break
                action = agent.select_action(obs, deterministic=args.eval_only)
                next_obs, reward, terminated, truncated, info = env.step(action)
                done = bool(terminated or truncated)

                if not args.eval_only:
                    agent.observe_transition(obs, action, reward, next_obs, done, info)
                    update_metrics = agent.update()
                else:
                    update_metrics = {}

                obs = next_obs
                ep_reward += reward
                cum_reward_total += float(reward)
                global_step += 1
                ws = info.get("window_stats")
                sim_time_total += float(getattr(ws, "total_duration_s", 0.0) or 0.0)
                ep_e_agent = float(getattr(ws, "cumulative_energy_J", 0.0) or 0.0) * 1000.0
                ep_e_uwb = float(getattr(ws, "ref_uwb_imu_cumulative_J", 0.0) or 0.0) * 1000.0
                ep_e_imu = float(getattr(ws, "ref_imu_only_cumulative_J", 0.0) or 0.0) * 1000.0
                rmse_val = float(info.get("rmse_error_m", info.get("mean_error_m", 0.0)))
                norm_energy = float(info.get("normalized_energy_saved", 0.0))
                _append_csv_row(macro_csv, MACRO_FIELDS, {
                    "episode": global_ep,
                    "macro_step": m_step,
                    "global_step": global_step,
                    "sim_time_total_s": round(sim_time_total, 4),
                    "duty_cycle_period": round(float(info.get("duty_cycle_period", 6.0)), 4),
                    "imu_only_percentage": round(float(info.get("imu_only_percentage", 0.5)), 4),
                    "reward": round(float(reward), 6),
                    "reward_performance": round(float(info.get("reward_performance", 0.0)), 6),
                    "reward_accuracy": round(float(info.get("reward_accuracy", 0.0)), 6),
                    "reward_violation": round(float(info.get("reward_violation", 0.0)), 6),
                    "reward_energy": round(float(info.get("reward_energy", 0.0)), 6),
                    "reward_smoothness": round(float(info.get("reward_smoothness", 0.0)), 6),
                    "reward_context": round(float(info.get("reward_context", 0.0)), 6),
                    "reward_zupt_waste": round(float(info.get("reward_zupt_waste", 0.0)), 6),
                    "reward_turn_risk": round(float(info.get("reward_turn_risk", 0.0)), 6),
                    "reward_stagnation": round(float(info.get("reward_stagnation", 0.0)), 6),
                    "kin_intensity": round(float(info.get("kin_intensity", 0.0)), 4),
                    "acc_gate": round(float(info.get("acc_gate", 1.0)), 4),
                    "cumulative_reward_episode": round(float(ep_reward), 6),
                    "cumulative_reward_total": round(float(cum_reward_total), 6),
                    "mean_error_m": round(float(info.get("mean_error_m", 0.0)), 6),
                    "rmse_error_m": round(rmse_val, 6),
                    "normalized_energy_saved": round(norm_energy, 4),
                    "mean_power_mW": round(float(info.get("mean_power_mW", 0.0)), 4),
                    "power_saved_percent": round(float(info.get("power_saved_percent", 0.0)), 3),
                    "energy_agent_total_mJ": round(energy_off["agent"] + ep_e_agent, 4),
                    "energy_ref_uwb_total_mJ": round(energy_off["uwb"] + ep_e_uwb, 4),
                    "energy_ref_imu_total_mJ": round(energy_off["imu"] + ep_e_imu, 4),
                })
                ep_errors.append(float(info.get("mean_error_m", 0.0)))
                ep_rmses.append(rmse_val)
                ep_powers.append(float(info.get("mean_power_mW", 0.0)))
                ep_saved.append(float(info.get("power_saved_percent", 0.0)))
                ep_periods.append(float(info.get("duty_cycle_period", 6.0)))
                ep_imu_pcts.append(float(info.get("imu_only_percentage", 0.5)))

                step_event: Dict[str, Any] = {
                    "event": "macro_step",
                    "episode": global_ep,
                    "macro_step": m_step,
                    "micro_steps": info.get("micro_steps", 0),
                    "horizon_k": info.get("horizon_k", args.k_steps),
                    "duty_cycle_period": round(float(info.get("duty_cycle_period", 6.0)), 3),
                    "imu_only_percentage": round(float(info.get("imu_only_percentage", 0.5)), 3),
                    "reward": round(float(reward), 4),
                    "cumulative_reward": round(float(ep_reward), 4),
                    "cumulative_reward_total": round(float(cum_reward_total), 4),
                    "sim_time_total_s": round(sim_time_total, 3),
                    "energy_agent_total_mJ": round(energy_off["agent"] + ep_e_agent, 3),
                    "energy_ref_uwb_total_mJ": round(energy_off["uwb"] + ep_e_uwb, 3),
                    "energy_ref_imu_total_mJ": round(energy_off["imu"] + ep_e_imu, 3),
                    "mean_error_m": round(float(info.get("mean_error_m", 0.0)), 4),
                    "rmse_error_m": round(rmse_val, 4),
                    "acc_gate": round(float(info.get("acc_gate", 1.0)), 3),
                    "reward_context": round(float(info.get("reward_context", 0.0)), 3),
                    "reward_stagnation": round(float(info.get("reward_stagnation", 0.0)), 3),
                    "kin_intensity": round(float(info.get("kin_intensity", 0.0)), 3),
                    "normalized_energy_saved": round(norm_energy, 4),
                    "mean_power_mW": round(float(info.get("mean_power_mW", 0.0)), 3),
                    "power_saved_percent": round(float(info.get("power_saved_percent", 0.0)), 2),
                }
                if update_metrics:
                    step_event["update"] = {k: round(float(v), 5) for k, v in update_metrics.items()}
                print(f"[PULSE_RL] {json.dumps(step_event)}", flush=True)

                if done:
                    break

            n_steps = max(1, len(ep_errors))
            mean_rmse = round(sum(ep_rmses) / max(1, len(ep_rmses)), 4) if ep_rmses else 0.0
            summary = {
                "event": "episode_end",
                "episode": global_ep,
                "episode_reward": round(ep_reward, 4),
                "mean_error_m": round(sum(ep_errors) / n_steps, 4),
                "rmse_error_m": mean_rmse,
                "mean_power_mW": round(sum(ep_powers) / n_steps, 3),
                "mean_power_saved_percent": round(sum(ep_saved) / n_steps, 2),
                "mean_period_s": round(sum(ep_periods) / n_steps, 3),
                "mean_imu_only_pct": round(sum(ep_imu_pcts) / n_steps, 3),
                "elapsed_s": round(time.time() - t0, 2),
                "cumulative_reward_total": round(cum_reward_total, 4),
            }
            # Fold this episode's energy into the all-episodes totals, then persist the row
            energy_off["agent"] += ep_e_agent
            energy_off["uwb"] += ep_e_uwb
            energy_off["imu"] += ep_e_imu
            _append_csv_row(episode_csv, EPISODE_FIELDS, {
                "episode": global_ep,
                "episode_reward": summary["episode_reward"],
                "cumulative_reward_total": round(cum_reward_total, 6),
                "mean_error_m": summary["mean_error_m"],
                "rmse_error_m": summary["rmse_error_m"],
                "mean_power_mW": summary["mean_power_mW"],
                "mean_power_saved_percent": summary["mean_power_saved_percent"],
                "mean_period_s": summary["mean_period_s"],
                "mean_imu_only_pct": summary["mean_imu_only_pct"],
                "sim_time_total_s": round(sim_time_total, 4),
                "energy_agent_total_mJ": round(energy_off["agent"], 4),
                "energy_ref_uwb_total_mJ": round(energy_off["uwb"], 4),
                "energy_ref_imu_total_mJ": round(energy_off["imu"], 4),
                "elapsed_s": summary["elapsed_s"],
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            })
            print(f"[PULSE_RL] {json.dumps(summary)}", flush=True)

            if not args.eval_only:
                latest_path = os.path.join(args.save_dir, f"{args.agent.lower()}_latest.pt")
                agent.save(latest_path)
                if ep_reward >= best_reward:
                    best_reward = ep_reward
                    best_path = os.path.join(args.save_dir, f"{args.agent.lower()}_best.pt")
                    agent.save(best_path)
    finally:
        env.close()

    return 0


def main(argv: Optional[List[str]] = None) -> int:
    args = _parse_args(argv)
    return run_training(args)


if __name__ == "__main__":
    sys.exit(main())
