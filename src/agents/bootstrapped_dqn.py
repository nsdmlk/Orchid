from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class BatchedEnsembleMLP(nn.Module):
    """M независимых MLP, вычисляемых параллельно за один forward."""

    def __init__(self, n_heads: int, in_dim: int, hidden_dim: int, out_dim: int):
        super().__init__()
        self.n_heads = n_heads
        self.w1 = nn.Parameter(torch.empty(n_heads, in_dim, hidden_dim))
        self.b1 = nn.Parameter(torch.empty(n_heads, 1, hidden_dim))
        self.w2 = nn.Parameter(torch.empty(n_heads, hidden_dim, hidden_dim))
        self.b2 = nn.Parameter(torch.empty(n_heads, 1, hidden_dim))
        self.w3 = nn.Parameter(torch.empty(n_heads, hidden_dim, out_dim))
        self.b3 = nn.Parameter(torch.empty(n_heads, 1, out_dim))
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for w, b in ((self.w1, self.b1), (self.w2, self.b2), (self.w3, self.b3)):
            fan_in = w.shape[1]
            bound = 1.0 / np.sqrt(fan_in)
            for m in range(self.n_heads):
                nn.init.kaiming_uniform_(w.data[m].t(), a=np.sqrt(5))
                nn.init.uniform_(b.data[m], -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, in_dim) -> returns (M, B, out_dim)
        """
        h = torch.einsum("bi,mio->mbo", x, self.w1) + self.b1
        h = F.relu(h)
        h = torch.einsum("mbi,mio->mbo", h, self.w2) + self.b2
        h = F.relu(h)
        out = torch.einsum("mbi,mio->mbo", h, self.w3) + self.b3
        return out


class BootstrappedQNet(nn.Module):
    """Bootstrapped DQN + замороженные Randomized Prior Functions."""

    def __init__(
        self,
        n_heads: int,
        n_states: int,
        n_actions: int,
        hidden_dim: int = 64,
        prior_scale: float = 1.0,
    ):
        super().__init__()
        self.n_states = n_states
        self.prior_scale = prior_scale
        self.trainable = BatchedEnsembleMLP(n_heads, n_states, hidden_dim, n_actions)
        self.prior = BatchedEnsembleMLP(n_heads, n_states, hidden_dim, n_actions)
        for p in self.prior.parameters():
            p.requires_grad_(False)

    def forward(self, state_ids: torch.Tensor) -> torch.Tensor:
        x = F.one_hot(state_ids.long(), num_classes=self.n_states).float()
        q = self.trainable(x)
        if self.prior_scale != 0.0:
            with torch.no_grad():
                prior_q = self.prior(x)
            q = q + self.prior_scale * prior_q
        return q


class MaskedReplayBuffer:
    def __init__(self, capacity: int, n_heads: int, mask_prob: float = 0.5, seed: int = 0):
        self.capacity = capacity
        self.n_heads = n_heads
        self.mask_prob = mask_prob
        self.rng = np.random.default_rng(seed)

        self.s = np.zeros(capacity, dtype=np.int64)
        self.a = np.zeros(capacity, dtype=np.int64)
        self.r = np.zeros(capacity, dtype=np.float32)
        self.s_next = np.zeros(capacity, dtype=np.int64)
        self.terminated = np.zeros(capacity, dtype=np.float32)
        self.masks = np.zeros((capacity, n_heads), dtype=np.float32)

        self.ptr = 0
        self.size = 0

    def add(self, s: int, a: int, r: float, s_next: int, terminated: bool) -> None:
        self.s[self.ptr] = s
        self.a[self.ptr] = a
        self.r[self.ptr] = r
        self.s_next[self.ptr] = s_next
        self.terminated[self.ptr] = float(terminated)
        self.masks[self.ptr] = (self.rng.random(self.n_heads) < self.mask_prob).astype(np.float32)

        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, device: torch.device):
        idx = self.rng.integers(0, self.size, size=batch_size)
        return self.batch(idx, device)

    def batch(self, indices: np.ndarray, device: torch.device) -> tuple[torch.Tensor, ...]:
        """Gather replay rows in the supplied order without consuming randomness."""
        return (
            torch.as_tensor(self.s[indices], device=device),
            torch.as_tensor(self.a[indices], device=device),
            torch.as_tensor(self.r[indices], device=device),
            torch.as_tensor(self.s_next[indices], device=device),
            torch.as_tensor(self.terminated[indices], device=device),
            torch.as_tensor(self.masks[indices].T, device=device),  # (M, B)
        )


@dataclass
class BootstrappedDQNConfig:
    n_heads: int = 10
    hidden_dim: int = 64
    prior_scale: float = 1.0
    lr: float = 1e-3
    batch_size: int = 64
    buffer_size: int = 50_000
    mask_prob: float = 0.5
    target_tau: float = 0.05
    ucb_coef: float = 1.0
    td_weight_beta: float = 0.0
    grad_clip: float = 10.0
    loss_type: str = "huber"       # "huber" или "mse"
    huber_delta: float = 1.0


@dataclass(frozen=True)
class DQNUpdate:
    loss: float
    tracked_residuals: int | None = None
    linear_residuals: int | None = None


class BootstrappedDQNAgent:
    def __init__(
        self,
        n_states: int,
        n_actions: int,
        gamma: float,
        cfg: Optional[BootstrappedDQNConfig] = None,
        seed: int = 0,
        device: Optional[str] = None,
    ):
        self.n_states = n_states
        self.n_actions = n_actions
        self.gamma = gamma
        self.cfg = cfg or BootstrappedDQNConfig()
        self.rng = np.random.default_rng(seed)

        torch.manual_seed(seed)
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.online = BootstrappedQNet(
            self.cfg.n_heads, n_states, n_actions, self.cfg.hidden_dim, self.cfg.prior_scale
        ).to(self.device)
        self.target = BootstrappedQNet(
            self.cfg.n_heads, n_states, n_actions, self.cfg.hidden_dim, self.cfg.prior_scale
        ).to(self.device)
        self.target.load_state_dict(self.online.state_dict())

        self.optimizer = torch.optim.Adam(self.online.trainable.parameters(), lr=self.cfg.lr)
        self.buffer = MaskedReplayBuffer(
            self.cfg.buffer_size, self.cfg.n_heads, self.cfg.mask_prob, seed=seed
        )
        self.active_head: int = 0

    def start_episode(self) -> None:
        """Вызывается в начале эпизода (для Thompson Sampling)."""
        self.active_head = int(self.rng.integers(0, self.cfg.n_heads))

    @torch.no_grad()
    def predict_q_samples(self, states: np.ndarray) -> np.ndarray:
        """Единый интерфейс для src/oracle.py -> (M, N_states, A)."""
        s_t = torch.as_tensor(states, dtype=torch.long, device=self.device)
        q = self.online(s_t)
        return q.cpu().numpy()

    @torch.no_grad()
    def select_action(
        self,
        state: int,
        mode: str = "passive",
        epsilon: float = 0.1,
    ) -> int:
        if mode == "passive" and self.rng.random() < epsilon:
            return int(self.rng.integers(0, self.n_actions))

        s_t = torch.tensor([state], dtype=torch.long, device=self.device)
        q_all = self.online(s_t)[:, 0, :]  # (M, A)

        if mode == "passive":
            return int(torch.argmax(q_all.mean(dim=0)).item())
        if mode == "thompson":
            return int(torch.argmax(q_all[self.active_head]).item())
        if mode == "ucb":
            score = q_all.mean(dim=0) + self.cfg.ucb_coef * q_all.std(dim=0, unbiased=False)
            return int(torch.argmax(score).item())
        raise ValueError(f"Неизвестный режим выбора действий: {mode}")

    def store_transition(self, s: int, a: int, r: float, s_next: int, terminated: bool) -> None:
        self.buffer.add(s, a, r, s_next, terminated)

    def update(self) -> Optional[float]:
        if self.buffer.size < self.cfg.batch_size:
            return None

        batch = self.buffer.sample(self.cfg.batch_size, self.device)
        return self.update_batch(batch).loss

    def update_batch(
        self,
        batch: tuple[torch.Tensor, ...],
        *,
        track_state_action: tuple[int, int] | None = None,
    ) -> DQNUpdate:
        """Apply one update, optionally counting masked-in Huber residuals."""
        s, a, r, s_next, term, masks = batch
        M, B = self.cfg.n_heads, a.numel()

        # Q_online(s, a): (M, B)
        q_all = self.online(s)
        a_idx = a.view(1, B, 1).expand(M, B, 1)
        q_sa = q_all.gather(2, a_idx).squeeze(-1)

        with torch.no_grad():
            # Double-DQN таргет отдельно для каждой головы
            next_actions = self.online(s_next).argmax(dim=-1, keepdim=True)  # (M, B, 1)
            q_next_all = self.target(s_next)
            q_next = q_next_all.gather(2, next_actions).squeeze(-1)          # (M, B)
            td_target = r.unsqueeze(0) + self.gamma * (1.0 - term.unsqueeze(0)) * q_next

            if self.cfg.td_weight_beta > 0.0:
                # Подавляем вес обновлений, где ансамбль сильно расходится по s_next
                next_std = q_next.std(dim=0, unbiased=False, keepdim=True)   # (1, B)
                td_weights = 1.0 / (1.0 + self.cfg.td_weight_beta * next_std)
            else:
                td_weights = 1.0

        tracked_residuals = linear_residuals = None
        if self.cfg.loss_type == "huber":
            # Huber has the same quadratic coefficient for all cutoffs.
            td_err = F.huber_loss(q_sa, td_target, reduction="none", delta=self.cfg.huber_delta)
            if track_state_action is not None:
                state, action = track_state_action
                with torch.no_grad():
                    tracked = (s == state) & (a == action) & masks.bool()
                    is_linear = (q_sa - td_target).abs() > self.cfg.huber_delta
                    tracked_residuals = int(tracked.sum().item())
                    linear_residuals = int((tracked & is_linear).sum().item())
        elif self.cfg.loss_type == "mse":
            td_err = F.mse_loss(q_sa, td_target, reduction="none")
        else:
            raise ValueError(f"Неизвестный loss_type: {self.cfg.loss_type}")
        weighted_mask = masks * td_weights
        loss = (td_err * weighted_mask).sum() / (weighted_mask.sum() + 1e-8)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.trainable.parameters(), self.cfg.grad_clip)
        self.optimizer.step()

        # Мягкое обновление целевой сети
        tau = self.cfg.target_tau
        with torch.no_grad():
            for p_t, p_o in zip(self.target.trainable.parameters(), self.online.trainable.parameters()):
                p_t.data.mul_(1.0 - tau).add_(tau * p_o.data)

        return DQNUpdate(float(loss.item()), tracked_residuals, linear_residuals)
