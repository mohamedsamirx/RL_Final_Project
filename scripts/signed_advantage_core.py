"""Finite-horizon base-policy values on a fixed, realized exogenous path."""
from dataclasses import dataclass


@dataclass
class Node:
    t: int
    energy: float
    path: int
    reward: float
    after: float
    child: int
    value: float
    solve_id: int


class SuffixGraph:
    """Exact float keys; iterative traversal avoids recursion on long episodes."""
    def __init__(self, end, step):
        self.end, self.step = end, step
        self.nodes, self.cache = [], {}

    def key(self, t, energy, path):
        return int(t), float(energy).hex(), int(path)

    def value(self, node):
        return 0.0 if node == -1 else self.nodes[node].value

    def get(self, t, energy, path):
        stack = []
        while t < self.end and self.key(t, energy, path) not in self.cache:
            reward, after, solve_id = self.step(t, energy, path)
            stack.append((t, energy, path, reward, after, solve_id))
            energy, t = after, t + 1
        child = -1 if t == self.end else self.cache[self.key(t, energy, path)]
        for t, energy, path, reward, after, solve_id in reversed(stack):
            node = Node(t, energy, path, reward, after, child,
                        reward + self.value(child), solve_id)
            child = len(self.nodes)
            self.nodes.append(node)
            self.cache[self.key(t, energy, path)] = child
        return child

    def prefix(self, node, horizon):
        if horizon < 0:
            raise ValueError("Negative horizon")
        total = 0.0
        for _ in range(horizon):
            if node == -1:
                break
            row = self.nodes[node]
            total += row.reward
            node = row.child
        return total


def stage(cash, price, solar, before, after, mark, connection):
    return cash - price * min(solar, connection) / 12 + mark * (after - before)


def advantage(graph, before, after, reward, horizon=None):
    if horizon is None:
        return reward + graph.value(after) - graph.value(before)
    if horizon < 1:
        raise ValueError("Horizon includes the current action")
    return reward + graph.prefix(after, horizon - 1) - graph.prefix(before, horizon)
