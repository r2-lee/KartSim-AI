#!/usr/bin/env python3
"""Milestone 2a: off-policy Held+Pulse trainer (frame stacking + demo buffer + factorized Discrete SAC).

Uses env-server 0x54 (16 ms Held+Pulse) with optional RSI.  Observations are
the 152-dim env observation, frame-stacked (default 4); the line dims are zero
when --line-obs is off, so this already runs without the human reference line.

Demo transitions come from the expert npz (bc_collect.py); online transitions
come from the policy.  The Q network is factorized over the 7 key heads:
Q(s,a) = sum_h Q_h(s,a_h).
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import struct
import subprocess
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import held_pulse

OBS_DIM = 152
H = len(held_pulse.KEYS)
S = held_pulse.STATES
N_LOGITS = H * S


def env_argv(mode: str, n: int, max_steps: int, reference: str = "") -> list[str]:
    return ["village_R01-track.1s", "practiceV1-param.xml", str(n), "1", mode, "1", str(max_steps), "1.0", "2",
            "0", "0", "0.4", "-1", "1636", "0", "-1", "-1", "0", "0.05", "1", "0", "0", "0", "0", "0", "0", "0", "0",
            "0", "7", "国服", reference, "0", "0", "", "", "0", "0", "0", "0", "0"]


class HeldPulseEnv:
    def __init__(self, n: int, mode: str = "train", reference: str = "", rsi: bool = False,
                 rsi_probability: float = 0.7, rsi_steps: int = 1200):
        node = shutil.which("node")
        if not node:
            raise SystemExit("node not found")
        env = {**os.environ, "KART_DUAL_BOOST": "assist", "KART_EXPERT_START": "1",
               "KART_LINE_OBS": os.environ.get("KART_LINE_OBS", "0"),
               "KART_PACE_MODE": "time", "KART_FINISH_BONUS": "500",
               "KART_TIME_PENALTY": "0", "KART_SPLIT_WEIGHT": "0"}
        if not rsi:
            env.pop("KART_RSI_ACTIONS", None)
        env["KART_RSI_PROBABILITY"] = str(rsi_probability)
        env["KART_RSI_EPISODE_STEPS"] = str(rsi_steps)
        self.n, self.mode = n, mode
        self.reference = reference
        self.process = subprocess.Popen([node, "env-server.mjs", *env_argv(mode, n, 7000, reference)],
                                        cwd=Path(__file__).resolve().parents[1] / "KartSim-src" / "client",
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.PIPE, env=env)
        header = self.process.stdout.read(20)
        if header[:4] != b"KRL1":
            raise SystemExit("env-server did not start")
        _, self.obs_dim, _, _ = struct.unpack("<iiif", header[4:])
        if self.obs_dim != OBS_DIM:
            raise SystemExit(f"unexpected observation dimension {self.obs_dim}")

    def reset(self) -> np.ndarray:
        self.process.stdin.write(b"\x52")
        self.process.stdin.flush()
        return np.frombuffer(self.process.stdout.read(self.n * OBS_DIM * 4), dtype=np.float32).copy().reshape(self.n, OBS_DIM)

    def step(self, actions: np.ndarray):
        payload = np.asarray(actions, dtype="<u2").tobytes()
        self.process.stdin.write(b"\x54" + payload)
        self.process.stdin.flush()
        raw = self.process.stdout.read(self.n * (2 * OBS_DIM + 6) * 4)
        buf = np.frombuffer(raw, dtype=np.float32)
        n_obs = self.n * OBS_DIM
        # env-server writes three block-major regions, not one row per env:
        #   [0:n_obs]              next_obs (after any auto-reset)
        #   [n_obs:2*n_obs]        final_obs (before auto-reset)
        #   [2*n_obs:2*n_obs+6*n]  tail (reward, done, outcome, progress, steps, raceMs)
        next_obs = buf[:n_obs].reshape(self.n, OBS_DIM).copy()
        final_obs = buf[n_obs:2 * n_obs].reshape(self.n, OBS_DIM).copy()
        tail = buf[2 * n_obs:].reshape(self.n, 6)
        return (next_obs, final_obs, tail[:, 0].copy(), tail[:, 1].astype(np.uint8),
                tail[:, 2].astype(np.int64), tail[:, 3].copy(), tail[:, 5].copy())

    def close(self):
        try:
            self.process.stdin.write(b"Q")
            self.process.stdin.flush()
        except OSError:
            pass
        self.process.kill()


class FrameStack:
    def __init__(self, n: int, k: int, obs_dim: int = OBS_DIM):
        self.n, self.k, self.obs_dim = n, k, obs_dim
        self.frames = np.zeros((n, k, obs_dim), dtype=np.float32)

    def reset(self, obs: np.ndarray) -> None:
        self.frames[:] = obs[:, None, :]

    def push(self, obs: np.ndarray, dones: np.ndarray) -> np.ndarray:
        self.frames[:, :-1] = self.frames[:, 1:].copy()
        self.frames[:, -1] = obs
        stack = self.frames.reshape(self.n, self.k * self.obs_dim).copy()
        for i in np.nonzero(dones)[0]:
            self.frames[i] = obs[i]
        return stack

    def advance(self, next_obs: np.ndarray, final_obs: np.ndarray, dones: np.ndarray) -> np.ndarray:
        """Build the replay next_stack with final_obs on terminal/truncated steps,
        then reset the interaction stack to the post-auto-reset next_obs."""
        last = np.where((dones > 0)[:, None], final_obs, next_obs)
        self.frames[:, :-1] = self.frames[:, 1:].copy()
        self.frames[:, -1] = last
        stack = self.frames.reshape(self.n, self.k * self.obs_dim).copy()
        for i in np.nonzero(dones)[0]:
            self.frames[i] = next_obs[i]
        return stack


class Replay:
    def __init__(self, capacity: int, stack_dim: int):
        self.capacity = capacity
        self.obs = np.zeros((capacity, stack_dim), dtype=np.float32)
        self.next = np.zeros((capacity, stack_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, H), dtype=np.uint8)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.done = np.zeros(capacity, dtype=np.uint8)
        self.steps = np.zeros(capacity, dtype=np.uint8)
        self.size = 0
        self.index = 0

    def add(self, obs, actions, rewards, next_obs, done, steps):
        n = len(rewards)
        for i in range(n):
            j = self.index
            self.obs[j] = obs[i]
            self.next[j] = next_obs[i]
            self.actions[j] = actions[i]
            self.rewards[j] = rewards[i]
            self.done[j] = done[i]
            self.steps[j] = steps[i]
            self.index = (self.index + 1) % self.capacity
            self.size = min(self.size + 1, self.capacity)

    def add_one(self, obs, action, reward, next_obs, done, steps):
        j = self.index
        self.obs[j] = obs
        self.next[j] = next_obs
        self.actions[j] = action
        self.rewards[j] = reward
        self.done[j] = done
        self.steps[j] = steps
        self.index = (self.index + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch: int, generator: np.random.Generator):
        index = generator.integers(0, self.size, size=batch)
        return (self.obs[index], self.actions[index], self.rewards[index],
                self.next[index], self.done[index], self.steps[index])


class Actor(nn.Module):
    def __init__(self, input_dim: int, hidden: int = 512):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, hidden), nn.Tanh(),
                                 nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, N_LOGITS))

    def forward(self, x):
        return self.net(x).view(-1, H, S)


class QNet(nn.Module):
    def __init__(self, input_dim: int, hidden: int = 512):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, hidden), nn.Tanh(),
                                 nn.Linear(hidden, hidden), nn.Tanh())
        self.value = nn.Linear(hidden, 1)
        self.adv = nn.Linear(hidden, N_LOGITS)

    def forward(self, x):
        h = self.net(x)
        v = self.value(h).view(-1, 1, 1)
        a = self.adv(h).view(-1, H, S)
        # Dueling decomposition with zero-mean advantages.  Without this the
        # seven per-head Q values can drift by opposite constants (only their
        # sum is supervised), which makes per-head min targets meaningless.
        return v / H + a - a.mean(-1, keepdim=True)


def demo_transitions(path: Path, frame_stack: int, line_obs: bool, geom_obs: bool, gamma: float,
                     mean: np.ndarray, var: np.ndarray, n_step: int = 10):
    data = np.load(path)
    obs = data["obs"].astype(np.float32)
    states = data["states"].astype(np.uint8)
    done = data["done"].astype(np.uint8)
    # Same native env reward as the online buffer; only the finish bonus is added,
    # so demo and online targets share one scale.
    rewards = data["reward"].astype(np.float32).copy() / 10.0
    rewards[done == 1] += 50.0
    if not line_obs and not geom_obs:
        obs[:, 87:] = 0.0
    obs = np.clip((obs - mean) / np.sqrt(var), -10, 10).astype(np.float32)
    n = len(obs)
    frames = np.zeros((n, frame_stack, OBS_DIM), dtype=np.float32)
    for k in range(frame_stack):
        shift = min(frame_stack - 1 - k, n - 1)
        frames[:, k] = (np.concatenate([np.repeat(obs[:1], shift, axis=0), obs[:n - shift]], axis=0)
                        if shift else obs)
    stacks = frames.reshape(n, frame_stack * OBS_DIM)
    next_stacks = np.concatenate([stacks[1:], stacks[-1:]], axis=0)
    if n_step <= 1:
        return stacks, states, rewards, next_stacks, done, np.ones(n, dtype=np.uint8)
    ns_rewards = np.zeros(n, dtype=np.float32)
    ns_next = np.zeros_like(next_stacks)
    ns_done = np.zeros(n, dtype=np.uint8)
    ns_steps = np.zeros(n, dtype=np.uint8)
    for t in range(n):
        horizon = min(n_step, n - t)
        end = t + horizon - 1
        window_done = np.nonzero(done[t:t + horizon])[0]
        if len(window_done):
            end = t + int(window_done[0])
        ns_rewards[t] = sum((gamma ** k) * float(rewards[t + k]) for k in range(end - t + 1))
        ns_next[t] = stacks[end] if done[end] else stacks[min(end + 1, n - 1)]
        ns_done[t] = done[end]
        ns_steps[t] = end - t + 1
    return stacks, states, ns_rewards, ns_next, ns_done, ns_steps


def act(actor: Actor, obs: torch.Tensor, generator: torch.Generator, deterministic: bool,
        temperature=1.0):
    with torch.no_grad():
        logits = actor(obs)
        if not deterministic and temperature is not None:
            logits = logits / temperature
        if deterministic:
            return logits.argmax(-1).cpu().numpy()
        probs = logits.softmax(-1)
        return torch.multinomial(probs.reshape(-1, S), 1, generator=generator).reshape(-1, H).cpu().numpy()


def encode_states(states: np.ndarray) -> np.ndarray:
    return np.asarray([held_pulse.encode(row) for row in states], dtype=np.uint16)


def evaluate(actor: Actor, args, device, generator, mean, var, expert_actions=None):
    env = HeldPulseEnv(1, mode="eval", reference=args.reference, rsi=False)
    frame = FrameStack(1, args.frame_stack)
    def norm(o):
        return np.clip((o - mean) / np.sqrt(var), -10, 10).astype(np.float32)

    def rollout(start: int, max_steps: int):
        obs = norm(env.reset())
        frame.reset(obs)
        progress0 = 0.0
        if start and expert_actions is not None:
            for i in range(start):
                nxt, final, reward, done, outcome, progress, race_ms = env.step(expert_actions[i:i + 1])
                frame.advance(norm(nxt), norm(final), done)
                progress0 = float(progress[0])
                if done[0]:
                    break
        for step in range(max_steps):
            stack = frame.frames.reshape(1, -1)
            states = act(actor, torch.from_numpy(stack).to(device), generator, True)
            nxt, final, reward, done, outcome, progress, race_ms = env.step(encode_states(states))
            frame.advance(norm(nxt), norm(final), done)
            if done[0]:
                return int(outcome[0]), float(race_ms[0]) / 1000.0, float(progress[0]) - progress0, step + 1
        return 0, 0.0, float(progress[0]) - progress0, max_steps

    try:
        full = rollout(0, 7000)
        rsi = []
        if expert_actions is not None:
            for start in (600, 1800, 3000, 4200, 5400):
                if start < len(expert_actions) - 100:
                    rsi.append(rollout(start, 600)[2])
        return (*full, float(np.mean(rsi)) if rsi else 0.0)
    finally:
        env.close()

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", type=Path, required=True)
    ap.add_argument("--reference", default="")
    ap.add_argument("--out", type=Path, default=Path("runs/offpolicy"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--frame-stack", type=int, default=4)
    ap.add_argument("--line-obs", action="store_true")
    ap.add_argument("--geom-obs", action="store_true")
    ap.add_argument("--rsi-actions", default="")
    ap.add_argument("--rsi-probability", type=float, default=0.7)
    ap.add_argument("--rsi-episode-steps", type=int, default=1200)
    ap.add_argument("--updates", type=int, default=100000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.997)
    ap.add_argument("--n-step", type=int, default=10)
    ap.add_argument("--kl-weight", type=float, default=1.0)
    ap.add_argument("--actor-every", type=int, default=1)
    ap.add_argument("--ema-tau", type=float, default=0.01)
    ap.add_argument("--temp-low", type=float, default=0.3)
    ap.add_argument("--temp-high", type=float, default=0.7)
    ap.add_argument("--alpha", type=float, default=0.01)
    ap.add_argument("--actor-lr", type=float, default=5e-5)
    ap.add_argument("--q-lr", type=float, default=3e-4)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--cql-weight", type=float, default=0.05)
    ap.add_argument("--tau", type=float, default=0.005)
    ap.add_argument("--demo-ratio", type=float, default=0.5)
    ap.add_argument("--actor-warmup-updates", type=int, default=1000)
    ap.add_argument("--bc-weight", type=float, default=0.0)
    ap.add_argument("--buffer", type=int, default=50000)
    ap.add_argument("--steps-per-iter", type=int, default=256)
    ap.add_argument("--updates-per-iter", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--hours", type=float, default=1.0)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--bc-init", default="")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--resume", default="")
    args = ap.parse_args()
    if args.rsi_actions:
        os.environ["KART_RSI_ACTIONS"] = args.rsi_actions
    os.environ["KART_LINE_OBS"] = "1" if args.line_obs else "0"
    os.environ["KART_GEOM_OBS"] = "1" if args.geom_obs else "0"
    expert_actions = (np.fromfile(args.rsi_actions, dtype="<u2")
                      if args.rsi_actions and Path(args.rsi_actions).is_file() else None)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device(args.device)
    stack_dim = args.frame_stack * OBS_DIM

    actor = Actor(stack_dim, args.hidden).to(device)
    q1 = QNet(stack_dim, args.hidden).to(device)
    q2 = QNet(stack_dim, args.hidden).to(device)
    q1_target = QNet(stack_dim, args.hidden).to(device)
    q2_target = QNet(stack_dim, args.hidden).to(device)
    q1_target.load_state_dict(q1.state_dict())
    q2_target.load_state_dict(q2.state_dict())
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        actor.load_state_dict(ckpt["actor"])
        q1.load_state_dict(ckpt.get("q1", ckpt.get("q")))
        q2.load_state_dict(ckpt.get("q2", ckpt.get("q1", ckpt.get("q"))))
        q1_target.load_state_dict(q1.state_dict())
        q2_target.load_state_dict(q2.state_dict())
    opt_a = torch.optim.Adam(actor.parameters(), lr=args.actor_lr)
    opt_q = torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=args.q_lr)

    demo_raw = np.load(args.demo)["obs"].astype(np.float32)
    if not args.line_obs and not args.geom_obs:
        demo_raw[:, 87:] = 0.0
    mean = demo_raw.mean(axis=0)
    var = np.maximum(demo_raw.var(axis=0), 1e-6)
    if args.bc_init:
        bc = torch.load(args.bc_init, map_location="cpu", weights_only=False)["policy"]
        if args.hidden != bc["actor.0.weight"].shape[0]:
            raise SystemExit(f"--hidden {args.hidden} does not match BC actor {bc['actor.0.weight'].shape[0]}")
        bc_mean = bc["obs_mean"].numpy().astype(np.float32).copy()
        bc_var = bc["obs_var"].numpy().astype(np.float32).copy()
        if not args.line_obs and not args.geom_obs:
            bc_mean[87:] = 0.0
            bc_var[87:] = 1.0
        mean, var = bc_mean, np.maximum(bc_var, 1e-6)
        bc_dim = bc["actor.0.weight"].shape[1]
        if bc_dim == stack_dim:
            # BC checkpoints use "actor.N.*"; Actor exposes the same layers as
            # "net.N.*".  strict=False does not map names, so rewriting the
            # prefix is required or nothing is loaded.
            bc_state = {key.replace("actor.", "net.", 1): value
                        for key, value in bc.items() if key.startswith("actor.")}
            missing = actor.load_state_dict(bc_state, strict=False)
            if missing.missing_keys or missing.unexpected_keys:
                raise SystemExit(f"BC actor keys do not match: {missing}")
            print(f"initialized Actor from {args.bc_init} (full {bc_dim}-input stack)", flush=True)
        elif bc_dim == OBS_DIM:
            offset = (args.frame_stack - 1) * OBS_DIM
            with torch.no_grad():
                actor.net[0].weight.zero_()
                actor.net[0].weight[:, offset:offset + OBS_DIM] = bc["actor.0.weight"]
                actor.net[0].bias.copy_(bc["actor.0.bias"])
                actor.net[2].weight.copy_(bc["actor.2.weight"])
                actor.net[2].bias.copy_(bc["actor.2.bias"])
                actor.net[4].weight.copy_(bc["actor.4.weight"])
                actor.net[4].bias.copy_(bc["actor.4.bias"])
                if not args.line_obs and not args.geom_obs:
                    actor.net[0].weight[:, offset + 87:offset + OBS_DIM] = 0.0
            print(f"initialized Actor from {args.bc_init} (current frame only)", flush=True)
        else:
            raise SystemExit(f"BC actor input {bc_dim} is neither {OBS_DIM} nor {stack_dim}")
    bc_ref = copy.deepcopy(actor).eval()
    for parameter in bc_ref.parameters():
        parameter.requires_grad_(False)
    ema_actor = copy.deepcopy(actor).eval()
    for parameter in ema_actor.parameters():
        parameter.requires_grad_(False)
    def norm(obs):
        return np.clip((obs - mean) / np.sqrt(var), -10, 10).astype(np.float32)

    demo = Replay(len(demo_raw), stack_dim)
    d_obs, d_act, d_rew, d_next, d_done, d_steps = demo_transitions(
        args.demo, args.frame_stack, args.line_obs, args.geom_obs, args.gamma, mean, var, args.n_step)
    demo_obs_t = torch.from_numpy(d_obs).float()
    demo_act_t = torch.from_numpy(d_act).long()
    bc_class = None
    demo.add(d_obs, d_act, d_rew, d_next, d_done, d_steps)
    online = Replay(args.buffer, stack_dim)
    print(f"demo transitions {demo.size}; frame stack {args.frame_stack}; device {device}", flush=True)

    envs = [HeldPulseEnv(args.envs, mode="train", reference=args.reference, rsi=bool(args.rsi_actions),
                         rsi_probability=args.rsi_probability, rsi_steps=args.rsi_episode_steps)
            for _ in range(args.workers)]
    frames = [FrameStack(args.envs, args.frame_stack) for _ in envs]
    for env, frame in zip(envs, frames):
        frame.reset(norm(env.reset()))
    pending = [deque(maxlen=args.n_step) for _ in range(len(envs) * args.envs)]
    temperatures = torch.from_numpy(np.where(np.arange(len(envs) * args.envs) % 2 == 0,
                                            args.temp_low, args.temp_high).astype(np.float32)).view(-1, 1, 1).to(device)

    args.out.mkdir(parents=True, exist_ok=True)
    log_path = args.out / "progress.csv"
    new_log = not log_path.exists()
    log = log_path.open("a", newline="")
    import csv
    writer = csv.writer(log)
    if new_log:
        writer.writerow(["updates", "env_steps", "hours", "fps", "demo", "online", "q_loss", "pi_loss", "eval_outcome", "eval_time", "eval_progress", "rsi_mean"])

    started = time.time()
    env_steps = updates = 0
    episode_reward = np.zeros(args.workers * args.envs, dtype=np.float64)
    last_eval = -1
    best_key = None
    while updates < args.updates and (time.time() - started) / 3600 < args.hours:
        iter_start = time.time()
        for _ in range(args.steps_per_iter):
            stacks = np.concatenate([frame.frames.reshape(args.envs, -1) for frame in frames], axis=0)
            states = act(actor, torch.from_numpy(stacks).to(device), generator, False, temperatures)
            actions = encode_states(states)
            offset = 0
            for env, frame in zip(envs, frames):
                next_obs, final_obs, reward, done, outcome, progress, race_ms = env.step(actions[offset:offset + args.envs])
                next_obs = norm(next_obs)
                final_obs = norm(final_obs)
                reward = reward.astype(np.float64).copy() / 10.0
                reward[(done == 1) & (outcome == 1)] += 50.0
                next_stack = frame.advance(next_obs, final_obs, done)
                for i in range(args.envs):
                    idx = offset + i
                    pending[idx].append((stacks[idx].copy(), states[idx].copy(), float(reward[i]),
                                         next_stack[i].copy(), int(done[i])))
                    queue = pending[idx]
                    if done[i] > 0:
                        last = queue[-1]
                        for j in range(len(queue)):
                            ret = sum((args.gamma ** k) * queue[j + k][2] for k in range(len(queue) - j))
                            online.add_one(queue[j][0], queue[j][1], ret, last[3], last[4], len(queue) - j)
                        queue.clear()
                    elif len(queue) >= args.n_step:
                        first = queue[0]
                        ret = sum((args.gamma ** k) * queue[k][2] for k in range(args.n_step))
                        online.add_one(first[0], first[1], ret, next_stack[i], 0, args.n_step)
                        queue.popleft()
                episode_reward[offset:offset + args.envs] += reward
                offset += args.envs
            env_steps += len(envs) * args.envs
        if online.size >= args.batch:
            for _ in range(args.updates_per_iter):
                n_demo = int(args.batch * args.demo_ratio) if demo.size else 0
                n_online = args.batch - n_demo
                obs, act_b, rew, nxt, done, steps = [], [], [], [], [], []
                if n_demo:
                    d = demo.sample(n_demo, rng)
                    obs.append(d[0]); act_b.append(d[1]); rew.append(d[2]); nxt.append(d[3]); done.append(d[4]); steps.append(d[5])
                if n_online:
                    o = online.sample(n_online, rng)
                    obs.append(o[0]); act_b.append(o[1]); rew.append(o[2]); nxt.append(o[3]); done.append(o[4]); steps.append(o[5])
                obs = torch.from_numpy(np.concatenate(obs)).to(device)
                nxt = torch.from_numpy(np.concatenate(nxt)).to(device)
                act_b = torch.from_numpy(np.concatenate(act_b)).long().to(device)
                rew = torch.from_numpy(np.concatenate(rew)).float().to(device)
                steps_b = torch.from_numpy(np.concatenate(steps)).float().to(device)
                # env-server done=2 is a time-limit truncation: bootstrap, not terminal.
                done_b = (torch.from_numpy(np.concatenate(done)).long() == 1).float().to(device)

                with torch.no_grad():
                    logp2 = F.log_softmax(actor(nxt), dim=-1)
                    p2 = logp2.exp()
                    ent2 = -(p2 * logp2).sum(dim=(1, 2))
                    # Sum each critic's seven heads before taking the twin min.
                    # Taking min per head first injects a large negative bias
                    # whenever the two critics disagree per head.
                    v2_1 = (p2 * q1_target(nxt)).sum(dim=(1, 2))
                    v2_2 = (p2 * q2_target(nxt)).sum(dim=(1, 2))
                    v2 = torch.min(v2_1, v2_2) + args.alpha * ent2
                    target = (rew + (args.gamma ** steps_b) * (1 - done_b) * v2).clamp(-200, 200)
                q1_all, q2_all = q1(obs), q2(obs)
                q1_taken = q1_all.gather(2, act_b.unsqueeze(2)).squeeze(2).sum(1)
                q2_taken = q2_all.gather(2, act_b.unsqueeze(2)).squeeze(2).sum(1)
                q_loss = F.mse_loss(q1_taken, target) + F.mse_loss(q2_taken, target)
                if args.cql_weight and n_demo > 0:
                    # CQL only on the demonstration half.  Applying it to online
                    # samples raises Q(s, a_executed) relative to the untried
                    # actions at crash states, which manufactures fake positive
                    # advantages for the very actions AWAC should reject.
                    cql1 = (torch.logsumexp(q1_all[:n_demo], dim=-1).sum(1) - q1_taken[:n_demo]).mean()
                    cql2 = (torch.logsumexp(q2_all[:n_demo], dim=-1).sum(1) - q2_taken[:n_demo]).mean()
                    q_loss = q_loss + args.cql_weight * (cql1 + cql2)
                opt_q.zero_grad(); q_loss.backward()
                nn.utils.clip_grad_norm_(list(q1.parameters()) + list(q2.parameters()), 10); opt_q.step()

                pi_loss = torch.tensor(0.0)
                if updates >= args.actor_warmup_updates and updates % args.actor_every == 0:
                    # AWAC: advantage-weighted BC on the real buffer actions.  The
                    # actor never takes a gradient through Q on an invented action.
                    with torch.no_grad():
                        q1_val, q2_val = q1(obs), q2(obs)
                        probs = F.softmax(actor(obs).detach(), dim=-1)
                        # Same fix as the target: reduce the seven heads to a
                        # scalar for each critic, then take the twin min.
                        v = torch.min((probs * q1_val).sum(dim=(1, 2)),
                                      (probs * q2_val).sum(dim=(1, 2)))
                        q_data = torch.min(
                            q1_val.gather(2, act_b.unsqueeze(2)).squeeze(2).sum(1),
                            q2_val.gather(2, act_b.unsqueeze(2)).squeeze(2).sum(1))
                        advantage = q_data - v
                        # Filter on the raw advantage.  Subtracting the batch
                        # mean used to turn negative advantages (mostly bad
                        # online actions) into positive AWAC weights.
                        scale = advantage.std().clamp(min=0.5)
                        weight = torch.where(advantage > 0,
                                             torch.exp((advantage / scale) * args.beta).clamp(max=20.0),
                                             torch.zeros_like(advantage))
                        bc_logp = F.log_softmax(bc_ref(obs), dim=-1)
                    logits = actor(obs)
                    logp = F.log_softmax(logits, dim=-1)
                    ce = sum(F.cross_entropy(logits[:, h, :], act_b[:, h], reduction="none")
                             for h in range(H)) / H
                    kl = (bc_logp.exp() * (bc_logp - logp)).sum(dim=(1, 2)).mean()
                    pi_loss = (weight * ce).mean() + args.kl_weight * kl
                    if args.bc_weight:
                        bi = torch.randint(0, len(demo_obs_t), (min(128, len(demo_obs_t)),))
                        bc_logits = actor(demo_obs_t[bi].to(device))
                        bc_ce = sum(F.cross_entropy(bc_logits[:, h, :], demo_act_t[bi, h].to(device))
                                    for h in range(H)) / H
                        pi_loss = pi_loss + args.bc_weight * bc_ce
                    opt_a.zero_grad(); pi_loss.backward()
                    nn.utils.clip_grad_norm_(actor.parameters(), 10); opt_a.step()
                    with torch.no_grad():
                        for ep, ap in zip(ema_actor.parameters(), actor.parameters()):
                            ep.mul_(1 - args.ema_tau).add_(ap, alpha=args.ema_tau)
                with torch.no_grad():
                    for tp, sp in zip(q1_target.parameters(), q1.parameters()):
                        tp.mul_(1 - args.tau).add_(sp, alpha=args.tau)
                    for tp, sp in zip(q2_target.parameters(), q2.parameters()):
                        tp.mul_(1 - args.tau).add_(sp, alpha=args.tau)
                updates += 1

        fps = (len(envs) * args.envs * args.steps_per_iter) / max(1e-6, time.time() - iter_start)
        q_val = float(q_loss.detach()) if online.size >= args.batch else 0.0
        pi_val = float(pi_loss.detach()) if online.size >= args.batch else 0.0
        if (args.eval_every > 0 and updates != last_eval and updates > 0
                and updates % args.eval_every < args.updates_per_iter):
            outcome, seconds, progress, steps, rsi_mean = evaluate(ema_actor, args, device, generator, mean, var,
                                                                  expert_actions)
            print(f"EVAL updates={updates} outcome={outcome} time={seconds:.2f} progress={progress:.0f} "
                  f"rsi_mean={rsi_mean:.0f}", flush=True)
            writer.writerow([updates, env_steps, f"{(time.time() - started) / 3600:.3f}", f"{fps:.0f}",
                             demo.size, online.size, f"{q_val:.4f}", f"{pi_val:.4f}", outcome, f"{seconds:.2f}",
                             f"{progress:.0f}", f"{rsi_mean:.0f}"])
            log.flush()
            last_eval = updates
            key = (1, -seconds) if outcome == 1 else (0, progress)
            if best_key is None or key > best_key:
                best_key = key
                torch.save({"actor": actor.state_dict(), "ema_actor": ema_actor.state_dict(),
                            "q1": q1.state_dict(), "q2": q2.state_dict(),
                            "obs_mean": mean, "obs_var": var, "args": vars(args), "updates": updates},
                           args.out / "best.pt")
        if updates % 100 < args.updates_per_iter:
            print(f"updates={updates} env_steps={env_steps} fps={fps:.0f} online={online.size} "
                  f"q={q_val:.4f} pi={pi_val:.4f} reward={episode_reward.mean():.2f}", flush=True)
        torch.save({"actor": actor.state_dict(), "ema_actor": ema_actor.state_dict(),
                    "q1": q1.state_dict(), "q2": q2.state_dict(),
                    "obs_mean": mean, "obs_var": var, "args": vars(args), "updates": updates},
                   args.out / "last.pt")
    for env in envs:
        env.close()
    log.close()
    print(f"RESULT offpolicy updates={updates} env_steps={env_steps} hours={(time.time() - started) / 3600:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
