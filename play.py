# play.py
import time
import numpy as np
import gymnasium as gym

from eval_runner import _load_net_and_meta, _greedy_action

def main(algo="double_dqn", env_id="CartPole-v1", seed=123):
    net, env, meta = _load_net_and_meta(algo, env_id)

    # MUST use render_mode="human" to see window
    env.close()
    env = gym.make(env_id, render_mode="human")

    obs, info = env.reset(seed=seed)

    total = 0.0
    done = False
    trunc = False

    while not (done or trunc):
        action = _greedy_action(net, np.asarray(obs, dtype=np.float32))
        obs, reward, done, trunc, info = env.step(action)
        total += float(reward)
        time.sleep(0.02)  # slow down so you can watch

    env.close()
    print(f"Total reward: {total}")
    print(f"Model: {meta['model_filename']} ({meta['algo']})")

if __name__ == "__main__":
    main()
