# Experiment: transistors per weight when weights are logic

Run on 2026-12-13. A first measurement of the `k = 1` end of the mapping dial: every weight has its own hardware and nothing is stored or fetched.

## What was built

[gen.py](gen.py) emits one layer `y = Wx` with random constant weights as plain Verilog. Activations are 8-bit unsigned. For 4-bit weights, each input's odd multiples (3x, 5x, 7x) are computed once and shared by every neuron, so a weight is only a choice of which line, shifted how far, feeds that neuron's sum. For ternary weights a weight is a connection to `+x`, `−x`, or nothing.

```sh
python3 gen.py int4 64 16 8 1 > layer.v     # mode, inputs, outputs, activation bits, seed
yosys -p "read_verilog layer.v; synth -flatten -top layer; abc -g cmos2; opt_clean; stat -tech cmos"
```

## Results

Yosys 0.71, mapped to NAND, NOR and NOT only, transistor count from `stat -tech cmos`. Counts are per weight including zeros.

| Weights | Layer | Nonzero | Transistors per weight |
|---|---|---|---|
| 4-bit signed, uniform | 64 → 16 | 92% | 522 |
| Ternary, 40% zeros | 64 → 16 | 60% | 226 |
| Ternary, 40% zeros | 256 → 16 | 60% | 236 |

### Full-precision weights

[gen_float.py](gen_float.py) builds the same kind of layer with weights shaped like 16-bit floats (bf16): a sign, 8 significant bits and a binary exponent. Because the weights are constants, the exponent is a fixed shift, which is wiring. The cost is in the significant bits: each weight becomes 3.4 shifted copies of its input on average, and the sums are wider.

| Weights | Layer | Transistors per weight |
|---|---|---|
| bf16-style | 16 → 8 | 1,534 |
| 4-bit signed | 16 → 8 | 545 |

So full-precision weights cost about 2.8× the logic of 4-bit weights here. Activations were kept at 8 bits in both; full-precision activations would widen every adder further and were not measured.

For comparison, Taalas HC1 comes to about 7 transistors per parameter all-in (53 billion transistors, 8 billion parameters).

## Reading

- Fully parallel logic costs roughly 30–75× the transistors per weight of a ROM fabric.
- Almost all of it is the adder tree. The multiply is gone: with low-bit weights it is wiring.
- The count per weight does not fall as the layer gets wider.

## Limits

- Pre-layout gate counts, not area after place and route. Wiring is not counted, and for this kind of design it will matter.
- The NAND/NOR-only gate set inflates the count. A real cell library has XOR and full-adder cells.
- Random weights, not a trained model.
- Combinational only, no pipeline registers.
- The 4-bit, 256-input case did not finish synthesis in the time allowed.
- No bit-serial variant was built. An estimate of one full adder and one flip-flop per weight puts it near 50–60 transistors, unmeasured.
