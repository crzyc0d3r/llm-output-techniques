# llm-output-techniques

Prompting techniques are usually explained with vibes. This repo gives four
of them **offline, measurable demonstrations** — no API keys, no GPU, just
numpy — by modeling each technique as what it actually is at the output
distribution level.

## The idea

Most complaints about LLM outputs map to a specific failure mode, and each
failure mode has a specific fix:

| Failure mode | Technique | Demo here |
|---|---|---|
| Shallow / unreliable reasoning | Chain-of-thought + **self-consistency** | `demo_self_consistency.py` |
| Inconsistent output format | **JSON prompting / constrained decoding** | `demo_json_constrained.py` |
| Unwanted content (hype words, jargon) | **Negative prompting** (token bans) | `demo_negative_prompting.py` |
| Mode collapse, low diversity | **Verbalized sampling** | `demo_verbalized_sampling.py` |
| Task format easier shown than told | Few-shot prompting | prompt-level only — no decoding analog, see note |
| Users overriding core rules | Prompt hierarchy (system > developer > user) | prompt-level only |
| Missing domain framing | Role/persona prompting | prompt-level only |
| Instructions ignored mid-reasoning | Attentive reasoning queries (structured CoT checklist) | prompt-level only |

The last four operate purely on the prompt/instruction channel, so they have
no honest simulation at the decoding level; the README rows keep the full
map visible.

## What each demo measures

1. **Self-consistency** — a stochastic reasoner that is right with
   probability *p* per sampled chain. Majority voting over *k* chains lifts
   accuracy well above *p* (a 35%-accurate reasoner passes 60% with enough
   votes) because correct answers repeat while errors scatter. Outputs a
   table and `self_consistency.png`.
2. **JSON prompting vs constrained decoding** — a generator with realistic
   JSON failure modes (chatty preambles, single quotes, invalid enum
   values) is checked with `json.loads` + schema validation: prompt-only
   lands around ~60–70% compliance, a tiny finite-state constrained decoder
   hits 100% by making invalid tokens unsampleable.
3. **Negative prompting** — a bigram generator biased toward hype words,
   under (a) no constraint, (b) reject-and-resample, (c) logit bans.
   Measures violation rate and attempts per output: masking wins on both.
4. **Verbalized sampling** — alignment collapse modeled as sharpening a
   long-tailed response distribution (`p^β`, β=3). Compares entropy,
   distinct outputs, and tail coverage for direct sampling, temperature,
   and "give me 5 candidates with probabilities" (sampling the verbalized
   distribution). Verbalizing restores diversity temperature can't.

## Code map

| File | Purpose |
|---|---|
| `demo_self_consistency.py` | Majority-vote accuracy vs number of sampled chains |
| `demo_json_constrained.py` | Schema compliance: prompt-only vs FSM-constrained decoding |
| `demo_negative_prompting.py` | Violation rate + retry cost of three enforcement policies |
| `demo_verbalized_sampling.py` | Diversity recovery after simulated alignment collapse |
| `requirements.txt` | numpy, matplotlib |

```mermaid
flowchart TD
    F1[shallow reasoning] --> T1[self-consistency voting]
    F2[broken formatting] --> T2[constrained JSON decoding]
    F3[unwanted content] --> T3[negative prompting / logit bans]
    F4[mode collapse] --> T4[verbalized sampling]
    T1 --> M[measured offline on toy generators]
    T2 --> M
    T3 --> M
    T4 --> M
```

## Run it

```bash
pip install -r requirements.txt
python demo_self_consistency.py
python demo_json_constrained.py
python demo_negative_prompting.py
python demo_verbalized_sampling.py
```

Each script is standalone, seeds its RNG, and prints its measurement; the
self-consistency demo also writes `self_consistency.png`.

## Related upstream work

- Self-consistency decoding: Wang et al., <https://arxiv.org/abs/2203.11171>
- Constrained/grammar decoding in practice:
  [outlines](https://github.com/dottxt-ai/outlines),
  [llama.cpp grammars](https://github.com/ggerganov/llama.cpp)
- Verbalized sampling: <https://arxiv.org/abs/2510.01171>
