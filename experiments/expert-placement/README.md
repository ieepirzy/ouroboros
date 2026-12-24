# Experiment: hot and cold experts

Run on 2026-12-13. A first-order simulation of one idea: in a mixture-of-experts model, put frequently used weights in fast logic and rarely used experts in dense ROM, and let the compiler choose from a routing profile.

**This is a model with synthetic routing data. No real model was run.** Its use is to show which effects are large and which assumptions decide the answer.

```sh
python3 sim.py                 # ROM at 64 rows per bitline
python3 sim.py --rom-rows 16   # shallower, faster, larger ROM
python3 sim.py --json
```

## Model

Shape from GLM-5.3's public figures: 753B parameters, about 40B active per token, 78 layers of which 75 are mixture-of-experts, 256 experts per layer, 8 chosen per token. Assuming equal-sized experts, that gives 38.3M parameters per expert and 17.0B parameters that are used on every token (attention, shared expert, dense layers).

| Constant | Value | Where it comes from |
|---|---|---|
| ROM, transistors per weight | 7 | Taalas HC1 all-in: 53B transistors ÷ 8B parameters |
| Bit-serial logic, transistors per weight | 55 | Estimate: one full adder and one flip-flop. Not built |
| Die | 53B transistors | One HC1 |
| ROM time per matrix product | rows × 8 bits × 0.667 ns | One row read per clock, 8-bit activations, the clock from Ankhdjet's 7 nm model |
| Logic time per matrix product | 8 bits × 0.667 ns | Bit-serial, same clock |
| ROM area at other depths | ×1.46 at 16 rows, ×1.15 at 32 | Total-area ratios from Ankhdjet's 7 nm depth sweep. Rough: those totals include a KV cache |
| Matrix products per layer | 3 for attention, 2 for the feed-forward part | Assumption |

**A layer waits for its slowest selected expert.** If any of the 8 is in ROM, the layer runs at ROM speed.

Routing is synthetic. Each layer has 32 "topics", each favouring 24 experts. Four regimes:

| Regime | Meaning |
|---|---|
| uniform | Every expert equally likely |
| skewed | Some experts are popular overall, no clustering |
| clustered | Tokens of a topic use that topic's experts; topics are equally common |
| concentrated | Clustered, and a few topics dominate the workload |

Two placement policies, each choosing from one sample and scored on a different sample: **by utilization** (most used first) and **by coverage** (greedy, preferring experts that complete tokens which are already nearly all in logic).

## Results

At 64 rows per bitline:

| Configuration | Dies | Tokens/s |
|---|---|---|
| Everything in ROM | 99 | 7,500 |
| Always-on weights in logic, all experts in ROM | 115 | 19,000 |
| Everything in bit-serial logic | 781 | 480,000 |

Promoting experts to logic, with always-on weights already in logic (by coverage; tokens/s):

| Experts in logic | Dies | uniform | skewed | clustered | concentrated |
|---|---|---|---|---|---|
| 0% | 115 | 19,000 | 19,000 | 19,000 | 19,000 |
| 10% | 182 | 19,000 | 19,200 | 19,200 | 31,100 |
| 20% | 248 | 19,000 | 19,900 | 20,200 | 40,600 |
| 30% | 315 | 19,000 | 21,400 | 21,200 | 51,200 |
| 50% | 448 | 19,100 | 27,000 | 25,300 | 74,800 |

Turning the ROM depth dial instead, with no experts promoted:

| Configuration | Dies | Tokens/s |
|---|---|---|
| Everything in ROM at 16 rows | 145 | 30,000 |
| Always-on in logic, experts in ROM at 16 rows | 160 | 71,000 |

## Reading

1. **Moving the always-on weights into logic is the best deal in the model.** They are 2% of the parameters and on the path of every token: 16 more dies for 2.5× the speed.
2. **Promoting experts barely helps speed unless the workload is concentrated.** Because a layer waits for its slowest expert, all 8 selected experts must be in logic at once. With uniform routing and half the experts promoted, that happens 0.4% of the time. Popularity alone is not enough, and neither is clustering alone. What pays is a workload dominated by a few topics.
3. **So hot/cold placement is a tool for specialized deployments.** A chip compiled for one kind of work can promote that work's experts and run it several times faster. A general-purpose chip gets almost nothing from it.
4. **A shallower ROM is a cheaper way to buy speed than promotion.** 16-row ROM with always-on logic gives 71,000 tokens/s at 160 dies. Reaching that by promotion takes about 450 dies even in the concentrated regime.
5. **Coverage beats utilization only when routing is clustered.** In the clustered regime at 50%, 26% of tokens are all-hot against 6%.
6. **The 10,000 tokens/s target is met at about 115 dies in this model.** The remaining problem is area, as before.

## What is not modelled

- **Real routing.** Everything above depends on how concentrated real workloads are. That needs a routing trace from a real model. Since then: [usage per expert of Qwen4-35B-A3B](../qwen4-on-a-chip/README.md#which-experts-are-used), which is not concentrated on broad text. Which experts are used together is still open.
- **Energy.** Promotion may pay in energy per token even where it does not pay in speed, since energy follows how often a weight is used, not the slowest expert. Not modelled.
- Time for attention scores, KV cache access, expert routing, and hops between dies.
- GLM-5.4's loop (28 layers run twice). The model uses 78 layer steps, not 106.
- Sharing one ROM readout among idle experts, and collisions when two share.
- Unequal expert sizes, and any layer-to-layer difference in routing.
