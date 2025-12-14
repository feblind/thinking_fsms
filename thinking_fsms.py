"""
Felix Blind
14.12.2025
"""
import random
import math

random.seed(101)

H, T = "H", "T"
ACTION_HEAD_STATE = 0
ACTION_TAILS_STATE = 1
THINKING_HEAD_STATE = 2
THINKING_TAILS_STATE = 3

class Coin:
    def __init__(self):
        self.p_heads = random.random()
        self.p_change = random.random() * 0.1

    def toss(self):
        if random.random() < self.p_change:
            self.p_heads = random.random()
        return H if random.random() < self.p_heads else T


def get_reward(state, toss_outcome):
    if state == ACTION_HEAD_STATE:
        return 1.0 if toss_outcome == H else -2.0
    if state == ACTION_TAILS_STATE:
        return 1.0 if toss_outcome == T else -2.0
    if state == THINKING_HEAD_STATE:
        return 0.5 if toss_outcome == H else -1.0
    if state == THINKING_TAILS_STATE:
        return 0.5 if toss_outcome == T else -1.0
    raise ValueError("invalid state")


class FSMQLearner:
    def __init__(self, α, γ, ε, coin=None):
        self.coin = coin or Coin()
        self.α = α
        self.γ = γ
        self.ε = ε
        self.n_states = 4
        self.n_actions = 4
        self.Q = [[0.0 for _ in range(self.n_actions)] for _ in range(self.n_states)]

    def _argmax(self, xs):
        best_i = 0
        best_v = xs[0]
        for i, v in enumerate(xs[1:], start=1):
            if v > best_v:
                best_v = v
                best_i = i
        return best_i

    def _choose_action(self, state):
        if random.random() < self.ε:
            return random.randrange(self.n_actions)
        return self._argmax(self.Q[state])

    def step(self, state, verbose=False):
        action = self._choose_action(state)
        toss_outcome = self.coin.toss()
        reqard = get_reward(state, toss_outcome)
        next_state = action
        if verbose:
            print(["ACTION_HEAD_STATE", "ACTION_TAILS_STATE", "THINKING_HEAD_STATE", "THINKING_TAILS_STATE"][action], reqard)

        q_state_action = self.Q[state][action]
        next_best = max(self.Q[next_state])
        self.Q[state][action] = q_state_action + self.α * (reqard + self.γ * next_best - q_state_action)

        return next_state, toss_outcome, reqard

    def train(self, steps, start_state=THINKING_HEAD_STATE, verbose=False):
        next_state = start_state
        for _ in range(steps):
            next_state, _, _ = self.step(next_state, verbose=verbose)
        return next_state

    def learned_transition_matrix(self, *, mode, temp=1.0):
        assert mode in ["greedy", "softmax"]
        P = [[0.0 for _ in range(self.n_states)] for _ in range(self.n_states)]
        if mode == "greedy":
            for state in range(self.n_states):
                action = self._argmax(self.Q[state])
                P[state][action] = 1.0
            return P

        if mode == "softmax":
            for state in range(self.n_states):
                row = self.Q[state]
                exps = [math.exp((reqard - max(row)) / max(temp, 1e-12)) for reqard in row]
                z = sum(exps)
                for action in range(self.n_actions):
                    P[state][action] = exps[action] / z
            return P



def print_transition_matrix(P, title):
    n = len(P)
    names = ["ACTION_HEAD_STATE", "ACTION_TAILS_STATE", "THINKING_HEAD_STATE", "THINKING_TAILS_STATE"]
    w = max(len(x) for x in names)
    cell_w = max(6, max(len(f"{P[i][j]:.2f}") for i in range(n) for j in range(n)))

    print(f"\n{title}")
    short_names = ["AH", "AT", "TH", "TT"]
    print(" " * (w + 2) + " ".join(f"{name:>{cell_w}}" for name in short_names))
    for i in range(n):
        print(f"{names[i]:<{w}}  " + " ".join(f"{P[i][j]:{cell_w}.2f}" for j in range(n)))



def main():

    learner = FSMQLearner(α=0.1, γ=0.95, ε=0.1)
    learner.train(steps=20000, verbose=True)

    P_greedy = learner.learned_transition_matrix(mode="greedy")
    P_soft = learner.learned_transition_matrix(mode="softmax", temp=0.5)

    print("Q:")
    for s, row in enumerate(learner.Q):
        print(s, ["% .3f" % v for v in row])

    print_transition_matrix(P_greedy, "P (greedy)  rows=from, cols=to")
    print_transition_matrix(P_soft,   "P (softmax, temp=0.5)  rows=from, cols=to")


if __name__ == "__main__":
    main()
