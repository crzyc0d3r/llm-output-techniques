"""Verbalized sampling: recover output diversity lost to mode collapse.

Alignment tuning (RLHF/DPO) tends to sharpen a model's output
distribution toward a few "safe" responses. We model this as raising a
long-tailed true distribution over 12 response templates to a power
beta > 1 and renormalizing (mode collapse).

Sampling strategies compared:

- direct sampling from the collapsed distribution
- temperature on the collapsed distribution (flattens everything,
  including junk ordering; helps only partially)
- verbalized sampling: ask for "5 candidate responses with their
  probabilities" -- verbalizing a distribution taps the underlying
  (pre-collapse) distribution over a candidate set, so we model it as
  sampling from the TRUE distribution restricted to 5 candidates drawn
  per query.

Metrics over many samples: Shannon entropy, distinct responses seen,
and coverage of tail templates.

Run:
    python demo_verbalized_sampling.py
"""

from collections import Counter

import numpy as np

RNG = np.random.default_rng(7)
N_TEMPLATES = 12
N_SAMPLES = 3000
BETA = 3.0  # alignment sharpening


def normalized(p):
    return p / p.sum()


def entropy(counts, n):
    p = np.array([c / n for c in counts.values()])
    return float(-(p * np.log2(p)).sum())


def sample_many(dist, n):
    draws = RNG.choice(N_TEMPLATES, size=n, p=dist)
    return Counter(draws.tolist())


def verbalized_sample_many(true_dist, collapsed, n, k=5):
    """Each query: model surfaces k candidates (weighted by what it would
    say anyway), but the verbalized probabilities follow the true dist."""
    out = Counter()
    for _ in range(n):
        cands = RNG.choice(N_TEMPLATES, size=k, replace=False, p=collapsed)
        w = normalized(true_dist[cands])
        out[int(RNG.choice(cands, p=w))] += 1
    return out


def report(name, counts, true_dist, n):
    h = entropy(counts, n)
    distinct = len(counts)
    tail = set(np.argsort(true_dist)[: N_TEMPLATES // 2])  # 6 rarest
    tail_cov = len(tail & set(counts)) / len(tail)
    print(f"{name:32s} entropy={h:5.2f} bits  "
          f"distinct={distinct:2d}/12  tail coverage={tail_cov:5.0%}")
    return h


def main():
    # Long-tailed "pretraining" distribution over response templates.
    true_dist = normalized(np.array([0.22, 0.16, 0.13, 0.10, 0.08, 0.07,
                                     0.06, 0.05, 0.04, 0.04, 0.03, 0.02]))
    collapsed = normalized(true_dist ** BETA)

    print(f"true dist entropy     : "
          f"{-(true_dist * np.log2(true_dist)).sum():.2f} bits")
    print(f"collapsed dist entropy: "
          f"{-(collapsed * np.log2(collapsed)).sum():.2f} bits "
          f"(beta={BETA})\n")

    print(f"observed over {N_SAMPLES} samples:")
    report("direct (collapsed model)",
           sample_many(collapsed, N_SAMPLES), true_dist, N_SAMPLES)

    temp = normalized(collapsed ** (1 / 1.8))  # temperature 1.8
    report("temperature 1.8 on collapsed",
           sample_many(temp, N_SAMPLES), true_dist, N_SAMPLES)

    report("verbalized sampling (5 cands)",
           verbalized_sample_many(true_dist, collapsed, N_SAMPLES),
           true_dist, N_SAMPLES)

    print()
    print("Asking for several candidates WITH probabilities makes the model")
    print("verbalize a distribution instead of emitting its mode, restoring")
    print("diversity that temperature alone cannot fully recover. The two")
    print("knobs are orthogonal and can be stacked.")


if __name__ == "__main__":
    main()
