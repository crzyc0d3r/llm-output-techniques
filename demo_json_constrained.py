"""JSON/structured prompting vs constrained decoding, measured.

Target schema: {"sentiment": <one of pos|neg|neutral>, "summary": <string>}

We simulate a generator with realistic failure modes when it is merely
*asked* for JSON (chatty preamble, single quotes, invalid enum values,
trailing commentary). Then we run the same generator under a tiny
finite-state constrained decoder that masks invalid continuations at
every step, so only schema-valid token sequences can be emitted.

Compliance is checked the honest way: json.loads + schema validation.

Run:
    python demo_json_constrained.py
"""

import json

import numpy as np

RNG = np.random.default_rng(0)

VALID_SENTIMENTS = ["positive", "negative", "neutral"]
# What an unconstrained model actually samples for the sentiment slot:
SENTIMENT_CANDIDATES = VALID_SENTIMENTS + ["very positive", "5/5", "POSITIVE!!", "mixed"]
SENTIMENT_PROBS = [0.30, 0.20, 0.14, 0.12, 0.09, 0.08, 0.07]

SUMMARY_WORDS = ["battery", "lasts", "all", "day", "screen", "is", "sharp",
                 "but", "speaker", "sounds", "thin"]


def sample_summary():
    n = RNG.integers(4, 9)
    return " ".join(RNG.choice(SUMMARY_WORDS, size=n))


def generate_unconstrained():
    """Prompted for JSON, but nothing enforces it."""
    sentiment = RNG.choice(SENTIMENT_CANDIDATES, p=SENTIMENT_PROBS)
    quote = "'" if RNG.random() < 0.12 else '"'   # sometimes single quotes
    body = (f"{{{quote}sentiment{quote}: {quote}{sentiment}{quote}, "
            f"{quote}summary{quote}: {quote}{sample_summary()}{quote}}}")
    out = body
    if RNG.random() < 0.18:                        # chatty preamble
        out = "Sure! Here is the JSON you asked for:\n" + out
    if RNG.random() < 0.10:                        # trailing commentary
        out = out + "\nLet me know if you need anything else!"
    return out


def generate_constrained():
    """Same generator, but a schema FSM masks invalid choices at each slot:
    fixed skeleton tokens, sentiment restricted to the enum, double quotes
    only, no text outside the object."""
    probs = np.array(SENTIMENT_PROBS[: len(VALID_SENTIMENTS)])
    probs = probs / probs.sum()                    # renormalize masked dist
    sentiment = RNG.choice(VALID_SENTIMENTS, p=probs)
    return json.dumps({"sentiment": sentiment, "summary": sample_summary()})


def is_compliant(text):
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return False
    return (
        isinstance(obj, dict)
        and set(obj) == {"sentiment", "summary"}
        and obj["sentiment"] in VALID_SENTIMENTS
        and isinstance(obj["summary"], str)
    )


def main():
    n = 2000
    free = sum(is_compliant(generate_unconstrained()) for _ in range(n))
    cons = sum(is_compliant(generate_constrained()) for _ in range(n))

    print(f"schema compliance over {n} generations")
    print("-" * 44)
    print(f"prompt-only ('please return JSON'): {free / n:6.1%}")
    print(f"constrained decoding (FSM mask)   : {cons / n:6.1%}")
    print()
    print("Prompt-level JSON works with any model or interface and gets you")
    print("most of the way; grammar-constrained decoding removes the failure")
    print("tail entirely by making invalid tokens unsampleable.")

    print("\nexample unconstrained failure:")
    while True:
        s = generate_unconstrained()
        if not is_compliant(s):
            print(s)
            break


if __name__ == "__main__":
    main()
