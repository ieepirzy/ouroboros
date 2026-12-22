# Experiment: what shared partial sums save as layers grow

Run on 2026-12-22. The digit classifier has at most 16 neurons per layer. This asks what the sharing pass ([ouroboros/lower/sharing.py](../../ouroboros/lower/sharing.py), `OPT-02`) does at the widths of real layers, and for which activation widths.

```sh
python experiments/sharing-scale/run.py                      # up to 1,024 neurons: about 10 minutes on two cores
python experiments/sharing-scale/run.py --neurons 16 64 256  # under a minute
```

A block of 32 inputs, random weights, and more and more neurons that read it. Ternary weights are 40% zeros. 4-bit weights are Gaussian, scaled so the largest reach ±7. The figure is **adder bits per weight**, the compiler's own estimate of full adders per weight: no synthesis, no layout. On the digit classifiers that estimate follows synthesized transistors within 6% ([measurements](../../docs/measurements.md)).

## Results

Adder bits per weight with no limit on nesting. The first column is without sharing.

**Ternary weights**

| Activation bits | No sharing | 16 neurons | 64 | 256 | 1,024 | Saving at 1,024 |
|---|---|---|---|---|---|---|
| 1 | 0.60 | 0.61 | 0.59 | 0.60 | 0.60 | none |
| 2 | 1.20 | 0.92 | 0.86 | 0.81 | 0.76 | 1.58× |
| 4 | 2.40 | 1.61 | 1.43 | 1.34 | 1.23 | 1.94× |
| 8 | 4.80 | 3.01 | 2.62 | 2.40 | 2.13 | 2.25× |

**4-bit weights**

| Activation bits | No sharing | 16 neurons | 64 | 256 | 1,024 | Saving at 1,024 |
|---|---|---|---|---|---|---|
| 1 | 0.95 | 0.89 | 0.96 | 0.96 | 0.95 | none |
| 2 | 1.91 | 1.47 | 1.51 | 1.42 | 1.33 | 1.44× |
| 4 | 3.82 | 2.61 | 2.57 | 2.36 | 2.17 | 1.76× |
| 8 | 7.64 | 4.90 | 4.74 | 4.25 | 3.87 | 1.97× |

"No sharing" is for 1,024 neurons. It varies by a few percent with the random draw, which is why some 16-neuron figures look low.

## Reading

- **Sharing gets better with more neurons, slowly.** From 64 neurons up, each fourfold increase takes off another 6 to 11%. A pair of inputs has only so many combinations of shift and sign, so with more neurons each one repeats more often.
- **It saves nothing on one-bit activations, at any size.** Two one-bit values add up to a two-bit value, so a neuron that reads the sum adds as many bits as before. A bit-serial design cannot gain from pairs. It needs groups of three, which the compiler now shares as well with `--share-adders` ([layout results](../wide-layer-layout/README.md#sharing-sums-of-three)). They are not in the table.
- **So activation bits per clock is a dial, not a choice between two designs.** An 8-bit activation can go through in 8, 4, 2 or 1 steps. Multiplying the adder bits by the steps gives the work for one whole activation:

  | Bits per clock | Clocks | Ternary, 1,024 neurons | 4-bit, 1,024 neurons |
  |---|---|---|---|
  | 1 | 8 | 0.60 × 8 = 4.8 | 0.95 × 8 = 7.6 |
  | 2 | 4 | 0.76 × 4 = 3.0 | 1.33 × 4 = 5.3 |
  | 4 | 2 | 1.23 × 2 = 2.5 | 2.17 × 2 = 4.3 |
  | 8 | 1 | 2.13 | 3.87 |

  Going from one bit per clock to two costs about 1.3× (ternary) or 1.4× (4-bit) the adders for twice the speed.
- The earlier finding that cost per weight does not fall as a layer gets wider ([logic-density](../logic-density/README.md)) is about more inputs per neuron, and was measured at 16 neurons without sharing. More neurons per input does lower it.

## Limits

- Random weights. Trained weights may repeat more or less.
- Adders only. The accumulator and registers that a bit-serial or digit-serial neuron needs are not counted. They weigh most on the narrow end, so the table above flatters it.
- **No wires.** A shared sum has to reach every neuron that uses it, and at 1,024 neurons that is the open question. Only layout can answer it. The [layout experiment](../wide-layer-layout/README.md) has since done so up to 256 neurons: sharing pays in groups of about 128.
- Greedy pairs in blocks of 32 inputs. The compiler's default is 64.
