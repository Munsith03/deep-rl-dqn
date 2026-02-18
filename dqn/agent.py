import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import Adam

from .model import QNetwork
from .replay_buffer import ReplayBuffer
from . import config


class DQNAgent:
    def __init__(self, state_dim: int, action_dim: int, device: torch.device):
        self.device = device
        self.action_dim = action_dim

        self.online = QNetwork(state_dim, action_dim).to(device)
        self.target = QNetwork(state_dim, action_dim).to(device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()

        self.optim = Adam(self.online.parameters(), lr=config.LR)
        self.buffer = ReplayBuffer(config.REPLAY_SIZE)

        self.steps = 0  # used for epsilon decay + target updates

    def epsilon(self) -> float:
        # linear decay
        t = min(self.steps, config.EPS_DECAY_STEPS)
        return config.EPS_START + (config.EPS_END - config.EPS_START) * (t / config.EPS_DECAY_STEPS)

    def act(self, state) -> int:
        eps = self.epsilon()
        if np.random.rand() < eps:
            return np.random.randint(self.action_dim)

        with torch.no_grad():
            s = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            q = self.online(s)
            return int(torch.argmax(q, dim=1).item())

    def remember(self, s, a, r, s2, done):
        self.buffer.push(s, a, r, s2, done)

    def train_step(self):
        # Wait until buffer has enough experiences
        if len(self.buffer) < config.WARMUP_STEPS:
            self.steps += 1
            return None

        if len(self.buffer) < config.BATCH_SIZE:
            self.steps += 1
            return None

        s, a, r, s2, done = self.buffer.sample(config.BATCH_SIZE)

        s = torch.tensor(s, dtype=torch.float32, device=self.device)
        a = torch.tensor(a, dtype=torch.int64, device=self.device).unsqueeze(1)
        r = torch.tensor(r, dtype=torch.float32, device=self.device).unsqueeze(1)
        s2 = torch.tensor(s2, dtype=torch.float32, device=self.device)
        done = torch.tensor(done, dtype=torch.float32, device=self.device).unsqueeze(1)

        # Q_pred = Q_online(s, a)
        q_pred = self.online(s).gather(1, a)

        # Target
        with torch.no_grad():
            if getattr(config, "USE_DOUBLE_DQN", False):
                # Double DQN: online selects action, target evaluates it
                next_actions = self.online(s2).argmax(dim=1, keepdim=True)  # a*
                q_next = self.target(s2).gather(1, next_actions)           # Q_target(s', a*)
            else:
                # Standard DQN
                q_next = self.target(s2).max(dim=1, keepdim=True)[0]

            y = r + config.GAMMA * q_next * (1.0 - done)

        loss = F.mse_loss(q_pred, y)

        self.optim.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.online.parameters(), 10.0)
        self.optim.step()

        # Step counter + target network update
        self.steps += 1
        if self.steps % config.TARGET_UPDATE_EVERY == 0:
            self.target.load_state_dict(self.online.state_dict())

        return float(loss.item())
