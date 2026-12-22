# Measurements

Figures the compiler has produced so far, with the command that reproduces each. Newest first.

Everything on this page is **pre-layout**: gate counts and logic depth from synthesis, with no wiring. Phase I's real figures are area and timing after place and route ([ROADMAP.md](../ROADMAP.md)). Treat these as a first look, not a result.

## 2026-12-22: full adders shared for energy

```sh
nix develop
python -m ouroboros cost models/digits_w4a4.json --out build --serial --share-adders energy
```

`--share-adders energy` builds a full adder once only if three neurons need it, and never lets one read another. In 7 nm layouts that saves energy: [experiments/wide-layer-layout](../experiments/wide-layer-layout/README.md#fewer-glitches). Here is what it costs in gates, on the bit-serial designs of the next section:

| Model | Full adders shared for | Transistors | Per weight | Depth of one clock |
|---|---|---|---|---|
| 4-bit | area | 56,890 | 48 | 42 |
| 4-bit | energy | 62,260 | 53 | 41 |
| 8-bit | area | 128,898 | 109 | 51 |
| 8-bit | energy | 139,236 | 118 | 49 |

That is 8 to 9% more transistors, so it is an option and not the default. These layers have 16 and 10 neurons, and few full adders find three readers. With 64 neurons it took 7% more cell area in layout.

## 2026-12-22: bit-serial

```sh
nix develop
python -m ouroboros cost models/digits_w4a4.json --out build --serial --share-adders
```

The same two models on another schedule: one bit of every activation per clock (`--serial`, [ouroboros/lower/serial.py](../ouroboros/lower/serial.py)). These counts include every register, at 24 transistors a bit: each neuron's running total and its output. Left out are the clock tree and the 8 or 12 registers that time the layers.

| Model | Schedule | Transistors | Per weight | Registers | Depth of one clock | Clocks per image |
|---|---|---|---|---|---|---|
| 4-bit | parallel (default) | 181,470 | 153 | 0 | 106 | 1 |
| 4-bit | bit-serial | 68,914 | 58 | 265 | 37 | 5 |
| 4-bit | **bit-serial, shared full adders** | **56,890** | **48** | 265 | 42 | 5 |
| 8-bit | parallel (default) | 473,094 | 400 | 0 | 143 | 1 |
| 8-bit | bit-serial | 156,928 | 133 | 478 | 46 | 8 |
| 8-bit | **bit-serial, shared full adders** | **128,898** | **109** | 478 | 51 | 8 |

- **Bit-serial takes 3.2× fewer transistors for the 4-bit model and 3.7× fewer for the 8-bit one.** Shared full adders are worth 17 to 18% of that design, since one bit at a time leaves shared sums of two nothing to save.
- **It is slower, but by less than it is smaller.** Counted in gates, an image takes 5 × 42 = 210 instead of 106, or 8 × 51 = 408 instead of 143. A register's own delay is not in that, and it counts against bit-serial.
- **Registers are 11% and 9% of the transistors.** They belong to a neuron, not to a weight, so wider neurons pay less for them: [experiments/wide-layer-layout](../experiments/wide-layer-layout/README.md#a-whole-bit-serial-neuron).
- Bit-exact against the golden model on the 540 held-out images, simulated clock by clock with images streamed back to back.

## 2026-12-22: shared full adders

```sh
nix develop
python -m ouroboros cost models/digits_w4a4.json --out build --share-levels 1 --share-adders
```

The same two models and the same counting as below, with one more option. A full adder that several neurons need is built once (`--share-adders`, off by default).

| Shared sums | 4-bit: transistors | with shared full adders | Depth | 8-bit: transistors | with shared full adders | Depth |
|---|---|---|---|---|---|---|
| none | 284,842 | 193,678 | 82 → 96 | 759,470 | 522,346 | 108 → 126 |
| 1 level | 204,406 | 184,492 | 91 → 103 | 539,026 | 477,506 | 127 → 138 |
| 2 levels (default) | 181,470 | 178,288 | 106 → 112 | 473,094 | 466,444 | 143 → 151 |

- **Alone, it saves 31 to 32%.** On top of the default shared sums only 1 to 2% is left to find.
- **With one level of shared sums it matches the default** to within 2% in area, at slightly less depth.
- Its real use is one-bit activations, where shared sums save nothing. Those are measured in layout: [experiments/wide-layer-layout](../experiments/wide-layer-layout/README.md#sharing-sums-of-three).

## 2026-12-22: shared sums and explicit adder trees

```sh
nix develop
python -m ouroboros cost models/digits_w4a4.json --out build                                   # the default
python -m ouroboros cost models/digits_w4a4.json --out build --share-levels 0 --adders word    # as on 2026-12-19
```

The same two models and the same counting as below, with two additions to the compiler. **Shared sums** (`OPT-02`): a partial sum that several neurons of a layer need is computed once. **Adder trees**: the compiler lays out each neuron's sum as full adders itself, instead of handing Yosys one wide addition. `--share-levels` sets how deep shared sums may be built from other shared sums; 9 is deeper than either model goes.

| Shared sums | Adders | 4-bit: transistors | Per weight | Depth | 8-bit: transistors | Per weight | Depth |
|---|---|---|---|---|---|---|---|
| none | word | 301,334 | 255 | 109 | 840,858 | 710 | 146 |
| none | tree | 284,842 | 241 | 82 | 759,470 | 641 | 108 |
| 1 level | tree | 204,406 | 173 | 91 | 539,026 | 455 | 127 |
| **2 levels (default)** | **tree** | **181,470** | **153** | **106** | **473,094** | **400** | **143** |
| no limit | tree | 172,728 | 146 | 114 | 450,040 | 380 | 160 |

Depth is the longest path through the whole model, in gates. All variants are bit-exact against the golden model on the 540 held-out images.

- **The default uses 40% fewer transistors for the 4-bit model and 44% fewer for the 8-bit one, at slightly lower depth.** Sharing brings the area down. The trees pay for the time it costs.
- **Sharing puts adders in front of the neurons, so it costs depth.** Two levels get most of the saving. One level is the choice for speed.
- **Where the trees win:** no sign extension, one constant per sum for sign corrections, bias and rounding, and a rounding step that needs no adder of its own.

### Predicting area without synthesis

A full adder turns three bits into two, so a sum costs about one full adder for each bit that goes in and does not come out. `SharedLayer.adder_bits()` counts those bits from the weights alone:

| Model | Share levels | Adder bits | Transistors | Transistors per adder bit |
|---|---|---|---|---|
| 4-bit | 0 | 5,371 | 284,842 | 53.0 |
| 4-bit | 2 | 3,734 | 181,470 | 48.6 |
| 4-bit | no limit | 3,595 | 172,728 | 48.0 |
| 8-bit | 0 | 14,193 | 759,470 | 53.5 |
| 8-bit | 2 | 9,307 | 473,094 | 50.8 |
| 8-bit | no limit | 8,999 | 450,040 | 50.0 |

The estimate takes milliseconds to seconds, and lands within 6% of synthesis with one constant of 51. Six points from two small models, before layout: enough to steer a search, not to quote as area.

How the saving changes with the number of neurons and the width of the activations is measured in [experiments/sharing-scale](../experiments/sharing-scale/README.md).

## 2026-12-19: the digit classifier as fully parallel logic

These figures are from before shared sums and adder trees. To get them now, add `--share-levels 0 --adders word`. The total depth is now measured through the whole model; for these two designs it is the same number as the sum over layers.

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
- No shared partial sums (`OPT-02`), and the sum of each neuron is left to Yosys to arrange. Both came later, see above.
- The 4-bit quantizer loses 6 points of accuracy against float. A better one changes the weights, and with them these counts.
