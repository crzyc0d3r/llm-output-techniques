"""Self-consistency: sample several reasoning chains, majority-vote the answer.

Offline analog: a stochastic "reasoner" solves a problem correctly with
probability p per sampled chain; wrong chains scatter across distractor
answers. Voting over k independent chains concentrates probability on
the correct answer, so accuracy climbs with k even though each single
chain is unchanged. This is the mechanism behind pairing chain-of-thought
prompting with self-consistency decoding.

Run:
    python demo_self_consistency.py
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

N_TRIALS = 4000
K_VALUES = [1, 3, 5, 9, 17, 33]
N_DISTRACTORS = 6  # wrong chains spread over these answers


def trial_accuracy(p_correct, k, rng):
    """Fraction of trials where the majority answer over k chains is correct."""
    hits = 0
    for _ in range(N_TRIALS):
        chains = np.where(
            rng.random(k) < p_correct,
            0,                                   # answer id 0 = correct
            rng.integers(1, N_DISTRACTORS + 1, size=k),
        )
        values, counts = np.unique(chains, return_counts=True)
        # ties broken at random, as a sampler would
        best = values[counts == counts.max()]
        hits += rng.choice(best) == 0
    return hits / N_TRIALS


def main():
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(8, 5))

    print(f"{'p(single chain)':>16s} | " +
          " ".join(f"k={k:<3d}" for k in K_VALUES))
    print("-" * (19 + 6 * len(K_VALUES)))
    for p in [0.35, 0.5, 0.65]:
        accs = [trial_accuracy(p, k, rng) for k in K_VALUES]
        print(f"{p:16.2f} | " + " ".join(f"{a:5.3f}" for a in accs))
        ax.plot(K_VALUES, accs, marker="o", label=f"single-chain p = {p}")

    ax.set_xlabel("chains sampled (k)")
    ax.set_ylabel("majority-vote accuracy")
    ax.set_title("Self-consistency: voting over sampled reasoning chains")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig("self_consistency.png", dpi=130)
    print("\nEven a 35%-accurate reasoner exceeds 60% with enough votes,")
    print("because wrong answers scatter while the right one repeats.")
    print("wrote self_consistency.png")


if __name__ == "__main__":
    main()
