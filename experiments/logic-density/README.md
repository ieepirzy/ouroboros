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

### Bit-serial: one activation bit at a time

The same generator with 1-bit activations gives the logic for one bit slice. A bit-serial design runs this once per activation bit and adds the slices in one shared accumulator per neuron, so this is its cost per weight apart from that accumulator.

| Weights | Layer | Transistors per weight |
|---|---|---|
| Ternary, 40% zeros | 256 → 16 | 29.5 |
| 4-bit signed | 256 → 16 | 92.5 |

This replaces the earlier unbuilt estimate of 55: ternary is cheaper than that, 4-bit is dearer. The ternary figure is close to one full adder per weight, which is the floor for adding in parallel with ordinary digital gates: every input to a sum costs one adder cell.

## How large a model fits entirely in logic

[capacity.py](capacity.py) divides a transistor budget by the per-weight figures above. A die is 53 billion transistors, which is what Taalas HC1 achieved on 6 nm; `--density 3` models a process three times denser.

| Silicon | Bit-serial (estimate, 55) | Parallel ternary | Parallel 4-bit | Parallel bf16-style |
|---|---|---|---|---|
| 1 die | 0.96B | 230M | 102M | 35M |
| 1 package, 9 dies side by side | 8.7B | 2.1B | 0.92B | 0.31B |
| Card, one side (16 dies) | 15B | 3.7B | 1.6B | 0.55B |
| Card, both sides (32 dies) | 31B | 7.4B | 3.3B | 1.1B |
| One wafer-scale part (56 die-equivalents) | 54B | 13B | 5.7B | 1.9B |

These count weights only. A language model also needs a KV cache, attention scoring and control, and logic this dense in wiring may not reach the transistor density a memory-like design does. Treat the figures as upper bounds.

## Reading

- Fully parallel logic costs roughly 30–75× the transistors per weight of a ROM fabric.
- Almost all of it is the adder tree. The multiply is gone: with low-bit weights it is wiring.
- The count per weight does not fall as the layer gets wider.

## Limits

- Pre-layout gate counts, not area after place and route. Wiring is not counted, and for this kind of design it will matter. Laid-out blocks are in [wide-layer-layout](../wide-layer-layout/README.md).
- The NAND/NOR-only gate set inflates the count. A real cell library has XOR and full-adder cells.
- Random weights, not a trained model.
- Combinational only, no pipeline registers.
- The 4-bit, 256-input case did not finish synthesis in the time allowed.
- The bit-serial figures cover one bit slice of combinational logic. The per-neuron accumulator, its registers and the control are not included.
- The capacity table below still uses the earlier estimate of 55 transistors per weight for bit-serial. With the measured figures, scale that column by 55/29.5 for ternary and 55/92.5 for 4-bit.
