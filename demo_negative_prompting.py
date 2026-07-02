"""Negative prompting, measured as token-level constraint enforcement.

Task: generate short product blurbs while avoiding a banned-word list
("revolutionary", "game-changing", ...). We compare three policies on a
tiny bigram language model:

1. no constraint            -- baseline violation rate
2. reject-and-resample      -- post-hoc filtering; correct but wasteful
3. logit ban (mask + renorm)-- banned words unsampleable at every step

The logit ban is the decoding-level analog of "do not use marketing
language" in the prompt: violations drop to zero with no retries.

Run:
    python demo_negative_prompting.py
"""

import numpy as np

RNG = np.random.default_rng(1)

VOCAB = [
    "the", "device", "battery", "camera", "design", "feels", "solid",
    "lasts", "long", "improves", "daily", "use", "revolutionary",
    "game-changing", "synergy", "disruptive", "seamless", "<eos>",
]
BANNED = {"revolutionary", "game-changing", "synergy", "disruptive"}
V = len(VOCAB)
IDX = {w: i for i, w in enumerate(VOCAB)}


def build_bigram_table():
    """Hand-tuned-ish bigram logits with a marketing-word bias baked in."""
    rng = np.random.default_rng(42)
    logits = rng.normal(0.0, 1.0, size=(V, V))
    for w in BANNED:                       # the model *likes* hype words
        logits[:, IDX[w]] += 1.2
    logits[:, IDX["<eos>"]] += 0.4
    return logits


LOGITS = build_bigram_table()


def sample_blurb(max_len=12, ban=False):
    tokens = ["the"]
    while len(tokens) < max_len:
        row = LOGITS[IDX[tokens[-1]]].copy()
        if ban:
            for w in BANNED:
                row[IDX[w]] = -np.inf      # logit ban: mask, then renormalize
        p = np.exp(row - row.max())
        p = p / p.sum()
        nxt = VOCAB[RNG.choice(V, p=p)]
        if nxt == "<eos>":
            break
        tokens.append(nxt)
    return tokens


def violates(tokens):
    return any(t in BANNED for t in tokens)


def main():
    n = 3000

    base_viol = sum(violates(sample_blurb()) for _ in range(n))

    attempts = 0
    for _ in range(n):
        while True:
            attempts += 1
            if not violates(sample_blurb()):
                break

    ban_viol = sum(violates(sample_blurb(ban=True)) for _ in range(n))

    print(f"banned words: {sorted(BANNED)}")
    print(f"over {n} blurbs each:")
    print("-" * 56)
    print(f"1. unconstrained          violation rate: {base_viol / n:6.1%}")
    print(f"2. reject-and-resample    violation rate:   0.0%   "
          f"(avg {attempts / n:.2f} attempts/blurb)")
    print(f"3. logit ban (mask)       violation rate: {ban_viol / n:6.1%}   "
          f"(1.00 attempts/blurb)")
    print()
    print("Telling the model what NOT to say is cheapest when enforced at")
    print("the decoding level: masked tokens simply cannot be sampled, and")
    print("the remaining probability mass is renormalized over allowed words.")


if __name__ == "__main__":
    main()
