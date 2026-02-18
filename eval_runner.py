from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Dict, Any, Tuple, List

import json
import time
import random

import numpy as np

import torch
import gymnasium as gym


DEFAULT_ENV_ID = "CartPole-v1"
CHECKPOINT_DIR = Path("outputs/checkpoints")


# -----------------------------
# Helpers
# -----------------------------
def _reset_env(env, seed: int):
    # Gymnasium reset returns (obs, info)
    return env.reset(seed=seed)


def _step_env(env, action: int):
    # Gymnasium step returns (obs, reward, terminated, truncated, info)
    return env.step(action)


def _get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _latest_checkpoint_for_algo(algo: str) -> Path:
    """
    Find the newest checkpoint in outputs/checkpoints that contains algo in filename.
    Example: double_dqn_cartpole.pt
    """
    if not CHECKPOINT_DIR.exists():
        raise FileNotFoundError(f"Checkpoint folder not found: {CHECKPOINT_DIR}")

    cands = sorted(CHECKPOINT_DIR.glob("*.pt"))
    cands = [p for p in cands if algo.lower() in p.name.lower()]

    if not cands:
        raise FileNotFoundError(f"No checkpoint found for algo='{algo}' in {CHECKPOINT_DIR}")

    # newest by mtime
    cands.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return cands[0]


def _greedy_action(net, obs: np.ndarray) -> int:
    """
    obs: shape (obs_dim,)
    """
    device = _get_device()
    x = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
    q = net(x)
    return int(torch.argmax(q, dim=1).item())


def _load_checkpoint(path: Path):
    """
    We support 2 common formats:
    1) torch.save({"model_state_dict": ..., "meta": {...}}, path)
    2) torch.save({"state_dict": ..., "meta": {...}}, path)
    3) torch.save(state_dict, path)
    """
    obj = torch.load(path, map_location=_get_device())

    meta = {}
    state = None

    if isinstance(obj, dict):
        if "model_state_dict" in obj:
            state = obj["model_state_dict"]
        elif "state_dict" in obj:
            state = obj["state_dict"]
        elif all(isinstance(k, str) for k in obj.keys()):
            # could be state_dict directly
            # heuristic: tensors in dict
            if any(torch.is_tensor(v) for v in obj.values()):
                state = obj

        meta = obj.get("meta", {}) if isinstance(obj, dict) else {}
    else:
        state = obj

    if state is None:
        raise ValueError(f"Unrecognized checkpoint format in: {path}")

    return state, meta


def _build_net_from_checkpoint(state_dict: dict):
    """
    We don't know your exact network class. But for CartPole, typical net is:
    Linear(obs_dim->128)->ReLU->Linear(128->128)->ReLU->Linear(128->n_actions)
    We'll infer sizes from state_dict shapes.
    """
    # Find first layer weight shape (out, in)
    # Find last layer weight shape (out, in) => out = action_dim
    weight_keys = [k for k in state_dict.keys() if k.endswith("weight")]
    if not weight_keys:
        raise ValueError("Could not infer network from checkpoint (no weight tensors).")

    # try to sort by layer order if named like 'fc1.weight', 'fc2.weight', ...
    weight_keys.sort()

    first_w = state_dict[weight_keys[0]]
    last_w = state_dict[weight_keys[-1]]

    obs_dim = int(first_w.shape[1])
    action_dim = int(last_w.shape[0])

    # choose hidden sizes from intermediate layers if present
    hidden1 = int(first_w.shape[0])

    # if there is a second layer weight, use its out as hidden2 else same
    hidden2 = hidden1
    if len(weight_keys) >= 2:
        second_w = state_dict[weight_keys[1]]
        hidden2 = int(second_w.shape[0])

    import torch.nn as nn

    class MLP(nn.Module):
        def __init__(self, obs_dim: int, action_dim: int, h1: int, h2: int):
            super().__init__()
            self.fc1 = nn.Linear(obs_dim, h1)
            self.fc2 = nn.Linear(h1, h2)
            self.fc3 = nn.Linear(h2, action_dim)

        def forward(self, x):
            x = torch.relu(self.fc1(x))
            x = torch.relu(self.fc2(x))
            return self.fc3(x)

    net = MLP(obs_dim, action_dim, hidden1, hidden2)
    net.load_state_dict(state_dict, strict=False)
    net.to(_get_device())
    net.eval()
    return net


def _load_net_and_meta(algo: str, env_id: str):
    ckpt = _latest_checkpoint_for_algo(algo)
    state, meta = _load_checkpoint(ckpt)
    net = _build_net_from_checkpoint(state)

    trained_at = meta.get("trained_at")
    if trained_at is None:
        # fallback to file mtime
        trained_at = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(ckpt.stat().st_mtime))

    meta_out = {
        "algo": algo,
        "model_filename": ckpt.name,
        "checkpoint_path": str(ckpt),
        "trained_at": trained_at,
        **(meta if isinstance(meta, dict) else {}),
    }

    env = gym.make(env_id)
    return net, env, meta_out


# -----------------------------
# Public API functions used by api.py
# -----------------------------
def evaluate_policy(
    algo: str = "double_dqn",
    episodes: int = 10,
    env_id: str = DEFAULT_ENV_ID,
    seed: int = 123,
) -> Dict[str, Any]:
    """
    Loads latest checkpoint for algo, runs greedy evaluation.
    Returns avg/min/max reward + model metadata.
    """
    net, env, meta = _load_net_and_meta(algo, env_id)

    rewards: List[float] = []
    base_seed = seed

    for i in range(episodes):
        s = base_seed + i
        obs, _ = _reset_env(env, s)
        total = 0.0

        done = False
        trunc = False
        while not (done or trunc):
            action = _greedy_action(net, np.asarray(obs, dtype=np.float32))
            obs, r, done, trunc, _ = _step_env(env, action)
            total += float(r)

        rewards.append(total)

    env.close()

    return {
        "algo": algo,
        "env_id": env_id,
        "episodes": episodes,
        "avg_reward": float(np.mean(rewards)) if rewards else 0.0,
        "min_reward": float(np.min(rewards)) if rewards else 0.0,
        "max_reward": float(np.max(rewards)) if rewards else 0.0,
        "rewards": rewards,
        **meta,
    }


def run_one_episode(
    algo: str = "double_dqn",
    env_id: str = DEFAULT_ENV_ID,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Runs exactly 1 greedy episode (epsilon=0) and returns reward + meta.
    """
    net, env, meta = _load_net_and_meta(algo, env_id)

    if seed is None:
        seed = random.randint(1, 10_000_000)

    obs, _ = _reset_env(env, seed)
    total = 0.0
    done = False
    trunc = False

    while not (done or trunc):
        action = _greedy_action(net, np.asarray(obs, dtype=np.float32))
        obs, r, done, trunc, _ = _step_env(env, action)
        total += float(r)

    env.close()

    return {
        "reward": float(total),
        "seed": seed,
        **meta,
    }


# -----------------------------
# ✅ NEW: Stream frames for browser play
# -----------------------------
@torch.no_grad()
def iter_episode_frames(
    algo: str,
    env_id: str = DEFAULT_ENV_ID,
    seed: Optional[int] = None,
    max_steps: int = 500,
):
    """
    Yields (frame_rgb, step_idx, total_reward, meta) for 1 greedy episode.
    frame_rgb is HxWx3 uint8 numpy array.
    """
    net, env, meta = _load_net_and_meta(algo, env_id)

    # Need render_mode="rgb_array" for browser streaming frames
    try:
        env.close()
    except Exception:
        pass
    env = gym.make(env_id, render_mode="rgb_array")

    if seed is None:
        seed = random.randint(1, 10_000_000)

    obs, _ = _reset_env(env, seed)
    total = 0.0
    done = False
    trunc = False

    for step_idx in range(max_steps):
        frame = env.render()
        yield frame, step_idx, total, meta

        action = _greedy_action(net, np.asarray(obs, dtype=np.float32))
        obs, r, done, trunc, _ = _step_env(env, action)
        total += float(r)

        if done or trunc:
            break

    # Final frame
    try:
        frame = env.render()
        yield frame, step_idx + 1, total, meta
    except Exception:
        pass

    env.close()
