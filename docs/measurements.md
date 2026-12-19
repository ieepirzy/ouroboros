# Measurements

Figures the compiler has produced so far, with the command that reproduces each. Newest first.

Everything on this page is **pre-layout**: gate counts and logic depth from synthesis, with no wiring. Phase I's real figures are area and timing after place and route ([ROADMAP.md](../ROADMAP.md)). Treat these as a first look, not a result.

## 2026-12-19: the digit classifier as fully parallel logic

```sh
nix develop
python -m ouroboros cost models/digits_w4a4.json --out build
python -m ouroboros cost models/digits_w8a8.json --out build
```

The model is the Phase I classifier, 64 → 16 → 10, 1,184 weights, with 5-bit inputs. It is lowered with one module per neuron, and Yosys 0.71 synthesizes each module and maps it to two-input NAND and NOR gates and inverters. Transistors are 4 per NAND or NOR and 2 per inverter. Depth is the number of gates on the longest path from input to output; the two layers are in series, so the model's depth is their sum.

**4-bit weights, 4-bit activations** (90.2% accuracy, 912 of 1,184 weights nonzero):

| Layer | Neurons | Weights | Gates | Transistors | Per weight | Depth |
|---|---|---|---|---|---|---|
| 0 | 16 | 1,024 | 69,410 | 258,334 | 252 | 65 |
| 1 | 10 | 160 | 11,527 | 43,000 | 269 | 44 |
| All | 26 | 1,184 | 80,937 | 301,334 | 255 | 109 |

**8-bit weights, 8-bit activations** (96.3% accuracy, 1,076 of 1,184 weights nonzero):

| Layer | Neurons | Weights | Gates | Transistors | Per weight | Depth |
|---|---|---|---|---|---|---|
| 0 | 16 | 1,024 | 176,719 | 668,794 | 653 | 83 |
| 1 | 10 | 160 | 45,791 | 172,064 | 1,075 | 63 |
| All | 26 | 1,184 | 222,510 | 840,858 | 710 | 146 |

"Per weight" divides by all weights, zeros included. Synthesis took 8 s for the 4-bit model and 21 s for the 8-bit one on two cores.

### Reading

- **Going from 4-bit to 8-bit costs 2.8× the transistors and 1.3× the depth.** Wider weights have more signed digits, so more terms per sum, and wider activations make every adder wider. That is the price of 6 points of accuracy with the current quantizer.
- **The second layer costs more per weight in the 8-bit model** (1,075 against 653) because its inputs are 8-bit activations, where the first layer's inputs are 5 bits.
- **The whole classifier is one path of 109 gates** in the 4-bit model: it computes an answer in the time a signal takes to pass through that many gates, with no clock. Turning that into nanoseconds needs a real cell library and routed wires.
- The 4-bit figure is about half of the 522 transistors per weight in [experiments/logic-density](../experiments/logic-density/README.md). That experiment used random weights with 8% zeros and 8-bit activations; this is a trained model with 23% zeros and 4- and 5-bit activations.

### One module per neuron against one flat module

The same 4-bit model as a single flat module, same script:

| Shape | Transistors | Depth | Synthesis time |
|---|---|---|---|
| One module per neuron | 301,334 | 109 | 8 s |
| Flat | 289,566 | 111 | 18 s |

Flat is 4% smaller, because the optimizer can share logic between neurons. Per neuron is faster, grows linearly with the model, can run in parallel, and gives a cost for each neuron. Both are simulated bit-exact against the golden model in the test suite.

### What had stalled synthesis before

Synthesis of this model did not finish in 250 s on 2026-12-14, and the flat module was blamed. The cause was a step in ABC's default script, `&fraig -x`: with it, synthesis did not finish in 60 s on 11 of the 16 first-layer neurons of the 8-bit model, each about 4,000 cells, and finished in 4 to 12 s on the other five. [ouroboros/backend/yosys.py](../ouroboros/backend/yosys.py) runs that script without the step. On a neuron where both finish, the transistor count differs by 0.3%.

### Limits

- No wiring, no placement, no timing. Each neuron reads up to 64 inputs, and routing them is not counted.
- NAND, NOR and NOT only. A real cell library has XOR and full-adder cells, which would lower the gate count and the depth.
- No shared partial products within a neuron (`OPT-02`), and the sum of each neuron is left to Yosys to arrange.
- The 4-bit quantizer loses 6 points of accuracy against float. A better one changes the weights, and with them these counts.
