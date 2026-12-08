"""Held + Pulse action codec (7 keys x 4 states, 2 bits each, uint16).

Matches `webclone/bench/action-space.ts` and env-server command 0x54.

  0 off       held=false -> []         held=true -> [up]          final false
  1 hold      held=false -> [down]     held=true -> []            final true
  2 re-press  held=false -> [down]     held=true -> [up, down]    final true
  3 tap       held=false -> [down, up] held=true -> [up]          final false

Why not raw edge deltas: a missed `up` prediction would leave a key stuck
forever.  Declaring the final held state every tick makes a one-tick mistake
self-correcting, while the pulse state still expresses EX / dual-boost /
tap-steering re-presses inside one 16 ms tick.

Key order (bit order, 2 bits each): left, right, up, down, drift, boost, exceed.
Dispatch order (canonical, same as the verified expert replay): up, down, left,
right, drift, boost, exceed.
"""
from __future__ import annotations

KEYS = ("left", "right", "up", "down", "drift", "boost", "exceed")
DISPATCH = ("up", "down", "left", "right", "drift", "boost", "exceed")
EDGE_ACTION = {"left": 0, "right": 1, "up": 2, "down": 3, "drift": 4, "boost": 5, "exceed": 8}
ACTION_EDGE = {action: key for key, action in EDGE_ACTION.items()}
STATES = 4
N_ACTIONS = STATES ** len(KEYS)  # 16384
PULSE_KEYS = {"up", "boost", "exceed"}


def encode(states) -> int:
    """[left, right, up, down, drift, boost, exceed] states -> uint16 action."""
    if len(states) != len(KEYS):
        raise ValueError(f"held+pulse needs {len(KEYS)} key states")
    action = 0
    for i, state in enumerate(states):
        value = int(state)
        if value != state or not 0 <= value < STATES:
            raise ValueError(f"invalid held+pulse state {state!r}")
        action |= value << (2 * i)
    return action


def decode(action: int, held: dict[str, bool]):
    """uint16 action + current held -> (edges, keys, states).

    edges: [(action_id, down), ...] in the canonical dispatch order.
    keys:  final held states.
    states: the 7 decoded state values.
    """
    if not isinstance(action, int) or not 0 <= action < N_ACTIONS:
        if int(action) != action or not 0 <= int(action) < N_ACTIONS:
            raise ValueError(f"invalid held+pulse action {action}")
        action = int(action)
    sequences: dict[str, list[bool]] = {}
    keys: dict[str, bool] = {}
    states: list[int] = []
    for i, key in enumerate(KEYS):
        before = bool(held.get(key, False))
        state = (action >> (2 * i)) & 3
        states.append(state)
        if state == 0:
            seq = [False] if before else []
        elif state == 1:
            seq = [] if before else [True]
        elif state == 2:
            seq = [False, True] if before else [True]
        else:
            seq = [False] if before else [True, False]
        sequences[key] = seq
        keys[key] = seq[-1] if seq else before
    edges = [(EDGE_ACTION[key], down) for key in DISPATCH for down in sequences[key]]
    return edges, keys, states


def states_from_edges(edges, held: dict[str, bool]):
    """Original fingering edges of one 16 ms tick -> (states, final held).

    Used to label BC data.  Raises ValueError when a key has more than two
    edges in one tick (the 4-state code cannot represent that).
    """
    per = {key: [] for key in KEYS}
    for edge in edges:
        action = edge["action"] if isinstance(edge, dict) else edge[0]
        down = edge["down"] if isinstance(edge, dict) else edge[1]
        key = ACTION_EDGE.get(action)
        if key is not None:
            per[key].append(bool(down))
    states: list[int] = []
    final: dict[str, bool] = {}
    for key in KEYS:
        seq, before = per[key], bool(held.get(key, False))
        if len(seq) > 2:
            raise ValueError(f"{key} has {len(seq)} edges in one tick; Held+Pulse cannot encode it")
        if not seq:
            state = 1 if before else 0
        elif not seq[-1]:
            # A single up is a plain release; two edges ending up are a tap.
            state = 3 if len(seq) == 2 else 0
        elif len(seq) == 2 or before:
            # [up, down], or a down while already held, is a re-press.
            state = 2
        else:
            state = 1
        final[key] = seq[-1] if seq else before
        states.append(state)
    return states, final
