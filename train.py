import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import matplotlib.pyplot as plt

from dqn.agent import DQNAgent
from dqn.utils import set_seed
from dqn import config


def get_device() -> torch.device:
    # Apple Silicon GPU (MPS) > CUDA > CPU
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def ensure_dirs():
    Path("outputs/plots").mkdir(parents=True, exist_ok=True)
    Path("outputs/checkpoints").mkdir(parents=True, exist_ok=True)


def ensure_metrics_file() -> Path:
    log_path = Path("outputs/metrics.jsonl")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if not log_path.exists():
        log_path.write_text("", encoding="utf-8")
    return log_path


def demo(agent: DQNAgent, episodes: int = 1):
    """Show a visual demo after training (slow), so keep it separate from training."""
    demo_env = gym.make(config.ENV_ID, render_mode="human")
    for _ in range(episodes):
        s, _ = demo_env.reset()
        total = 0.0
        for _ in range(500):
            a = agent.act(s)
            s, r, terminated, truncated, _ = demo_env.step(a)
            total += float(r)
            if terminated or truncated:
                break
        print(f"[DEMO] reward: {total:.1f}")
    demo_env.close()


def main():
    set_seed(config.SEED)
    ensure_dirs()
    log_path = ensure_metrics_file()

    # Which algorithm is running (for comparison)
    algo = "double_dqn" if getattr(config, "USE_DOUBLE_DQN", False) else "dqn"

    # Training env (NO RENDER for speed)
    env = gym.make(config.ENV_ID)
    _obs, _info = env.reset(seed=config.SEED)

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    device = get_device()
    print(f"Using device: {device} | Algo: {algo}")

    agent = DQNAgent(state_dim, action_dim, device)

    rewards = []
    losses = []

    for ep in range(1, config.MAX_EPISODES + 1):
        s, _ = env.reset()
        total_reward = 0.0
        ep_losses = []

        for _t in range(config.MAX_STEPS_PER_EPISODE):
            a = agent.act(s)
            s2, r, terminated, truncated, _ = env.step(a)
            done = terminated or truncated

            agent.remember(s, a, r, s2, done)

            loss = agent.train_step()
            if loss is not None:
                ep_losses.append(loss)

            total_reward += float(r)
            s = s2

            if done:
                break

        mean_loss = float(np.mean(ep_losses)) if ep_losses else 0.0
        rewards.append(total_reward)
        losses.append(mean_loss)

        eps = float(agent.epsilon())

        # Console log
        if ep % 10 == 0:
            print(
                f"Episode {ep:4d} | Reward: {total_reward:6.1f} | "
                f"Eps: {eps:.3f} | Loss: {mean_loss:.4f} | Algo: {algo}"
            )

        # Save live metrics for monitoring dashboard (append)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {
                        "episode": ep,
                        "reward": total_reward,
                        "loss": mean_loss,
                        "epsilon": eps,
                        "algo": algo,
                    }
                )
                + "\n"
            )

    env.close()

    # Plot rewards
    plt.figure()
    plt.plot(rewards)
    plt.title(f"Reward vs Episode ({algo})")
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.savefig(f"outputs/plots/rewards_{algo}.png", dpi=200)

    # Plot losses
    plt.figure()
    plt.plot(losses)
    plt.title(f"Loss vs Episode ({algo})")
    plt.xlabel("Episode")
    plt.ylabel("Loss")
    plt.savefig(f"outputs/plots/loss_{algo}.png", dpi=200)

    # Save model with algorithm name
    torch.save(agent.online.state_dict(), f"outputs/checkpoints/{algo}_cartpole.pt")

    # Print simple validation
    if len(rewards) >= 100:
        print("Avg reward last 100:", float(np.mean(rewards[-100:])))
        print("Max reward:", float(np.max(rewards)))

    print("Saved model + plots + metrics in outputs/")

    # Visual demo AFTER training (optional)
    demo(agent, episodes=1)


if __name__ == "__main__":
    main()
