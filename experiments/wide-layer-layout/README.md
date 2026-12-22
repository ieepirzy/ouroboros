# Experiment: laying out one block of a wide layer at 7 nm

Run on 2026-12-22. Two questions were open after the sharing pass (`OPT-02`). Do the wires that carry shared sums to many neurons eat what sharing saves? And is logic dense enough to hold a language model, or does that take ROM?

**Short answers.**

- Sharing survives layout up to 128 neurons and starts to lose at 256, so a wide layer should share in groups of about 128.
- A whole bit-serial neuron, with its registers, running total and clock tree, takes **0.143 µm² per ternary weight**, or 0.156 in the version that uses less energy. That is 2.3 to 2.6× the best estimate for ROM, and still puts a 2-billion-weight model on one die.
- It uses every weight in every clock, where a 64-row ROM uses each once in 64. At full speed that is about 10× the ROM's work per mm².
- Heat does not allow full speed. At the heat density of a GPU the logic does 1.7 to 1.8× the work per mm² of a ROM that could keep its speed, and that ROM probably cannot. So the next gain is energy, not area.
- Flips that do no work took 40% of the energy of neurons with shared adders. [Better trees and less sharing](#fewer-glitches) cut that waste by a quarter to a third, and the whole by 6 to 10%.

## How to run it

```sh
nix develop .#layout                                        # the usual tools and OpenROAD
experiments/wide-layer-layout/fetch.sh                      # ASAP7 cell library, about 45 MB
python experiments/wide-layer-layout/run.py --neurons 16    # one block, under a minute
xargs -P2 -L1 python experiments/wide-layer-layout/run.py --threads 1 < experiments/wide-layer-layout/cases.txt    # all, one to two hours
python experiments/wide-layer-layout/power.py experiments/wide-layer-layout/out/ternary_b1_128x64_s0_u88
python experiments/wide-layer-layout/power.py experiments/wide-layer-layout/out/ternary_b1_128x64_s0_u85_t
python experiments/wide-layer-layout/power.py experiments/wide-layer-layout/out/ternary_b8_128x64_s0_u84_te_serial
python experiments/wide-layer-layout/one_neuron.py          # a neuron of 2,560 inputs, and a ROM's readout for one
```

Add `--serial` for whole bit-serial neurons (`--bits` is then the number of clocks per input). `power.py` works on any block and takes one to five minutes.

A block is a few dozen inputs read by many neurons. A real layer is that block repeated along its inputs, so the block's outputs are partial sums. Weights are random: ternary with 40% zeros, or 4-bit Gaussian. The compiler lowers the block with `adders="cells"`, Yosys maps it to ASAP7 (a predictive 7 nm library) and OpenROAD places and routes it on metal layers M2 to M7. The hardware is checked against the golden model before mapping, on 200 random inputs. `power.py` checks the placed gates again, on 100 (10 for bit-serial blocks).

"Fits" means that global routing ends with no overflow. Detailed routing is stricter, and only a few blocks went through it (see [Limits](#limits)). "Fill" is the cell area after synthesis over the area of the block.

## Do wires kill sharing?

Ternary weights, 4-bit activations, 32 inputs. First, all at 70% fill if they fit, to see what widening does to the wires:

| Neurons | Tracks used, no sharing | Tracks used, shared | Area per weight, no sharing | Area per weight, shared |
|---|---|---|---|---|
| 16 | 26% | 28% | 0.706 µm² | 0.609 µm² |
| 64 | 35% | 48% | 0.691 µm² | 0.523 µm² |
| 128 | 42% | 65% | 0.698 µm² | 0.493 µm² |
| 256 | 47% | **81%, does not fit** (at 62% fill) | 0.700 µm² | (0.526 µm²) |

Then the densest version of each that was tried and fits:

| Neurons | No sharing | Shared | Sharing saves |
|---|---|---|---|
| 64 | 0.568 µm² (85% fill) | 0.431 µm² (85%) | 24% |
| 128 | 0.597 µm² (82%) | **0.423 µm² (82%)** | **29%** |
| 256 | 0.598 µm² (82%) | 0.603 µm² (54%) | nothing |

- **Sharing does not die, it has a best size.** Up to 128 neurons the wires fit and the saving is real. At 256 the block must be spread out to make room for them, and the saving is gone.
- **Little is lost by stopping there.** Going from 128 to 256 neurons removes only 5% more adder bits. A layer with thousands of neurons can be cut into groups of 128 that share among themselves.
- **Two more metal layers move the limit.** With M8 and M9 the shared 256-neuron block fits at 64% fill, at 0.509 µm². Any denser and its 2,688 pins no longer fit around the edge. Those layers are then not free for wires that cross the block.
- Without sharing, wires are not a problem at any of these sizes.

## Is logic dense enough?

The densest form takes one activation bit per clock. First only the adders, without registers:

| Adders alone, ternary weights | µm² per weight |
|---|---|
| 64 inputs × 128 neurons | 0.140 (88% fill) |
| **The same with shared full adders** | **0.108** (85%) |

4-bit weights take 0.187 µm² each with shared full adders (64 × 64).

### A whole bit-serial neuron

`--serial` lays out what `lower_serial` generates: the adders, a register for each neuron's running total, one for the bits that leave it, and a clock tree. Ternary weights, 8-bit activations. Full adders are shared for the least area, for less energy ([Fewer glitches](#fewer-glitches)), or not at all:

| Inputs × neurons | Metal | Shared for | Densest fill that fits | µm² per weight | One clock |
|---|---|---|---|---|---|
| 64 × 64 | M2 to M7 | area | 84% | 0.217 | 1.43 ns |
| 128 × 64 | M2 to M7 | area | 84% | 0.170 | 1.59 ns |
| 128 × 64 | M2 to M7 | energy | 86% | 0.173 | 1.47 ns |
| 128 × 64 | M2 to M7 | not shared | 86% | 0.201 | 1.37 ns |
| 128 × 128 | M2 to M7 | area | 78% | 0.180 | 1.80 ns |
| 128 × 128 | M2 to M9 | area | 82% | 0.172 | 1.70 ns |
| 256 × 64 | M2 to M7 | energy | 76% | 0.166 | 1.73 ns |
| **256 × 64** | **M2 to M9** | **area** | **84%** | **0.143** | **1.82 ns** |
| 256 × 64 | M2 to M9 | energy | 81% | 0.156 | 1.65 ns |
| 256 × 64 | M2 to M9 | not shared | 86% | 0.175 | 1.64 ns |

- **Registers belong to neurons, not to weights.** A neuron has 13 to 15 register bits here, whatever its width. With the adders and gates of the running total that is about 6 µm² of cells per neuron: half of all cells with 64 inputs, a third with 128, a fifth with 256.
- **At the width of a real layer they all but vanish.** One ternary neuron of 2,560 inputs maps to 311 µm² of cells as bare one-bit adders and to 320 µm² as a bit-serial neuron, 3% more. With the requantizer of a hidden layer it is 322 µm². These three are cells of a single neuron after mapping, without sharing or layout (`one_neuron.py`).
- **Wires are what stops wide neurons.** Shared for area, wire length per weight grows from 10 µm in the 64 × 64 block to 13 µm at 256 × 64. On metal up to M7 that 256-input block does not fit even at 72% fill (2 overflows). Shared for energy it needs fewer wires and fits at 76%. With M8 and M9 both get denser, but those layers are then not free for wires that cross the block. Blocks of 512 inputs did not fit at the fills we tried with an earlier version of the compiler (66% up to M7, 74% and 64% up to M9). We stopped the router while it was still working on them.
- A matrix product with 8-bit activations takes 8 clocks.

### Against ROM

[Ankhdjet](https://github.com/mpai17/ankhdjet) publishes figures for mask ROM at 7 nm. **None of them is a drawn cell.** Its block of 655,360 weights is placed and clocked, but the ROM inside is a black box whose cell area (0.070 µm² per weight) is an estimate. With its margins the block comes to 0.098 µm². Around it are a row counter and result registers, and no accumulators. The figures below come from its whole-model estimate instead, which does charge for sense circuits and accumulators. We took out the KV cache, attention and 12% die overhead.

| Ternary weights | µm² per weight | Each weight is used every | Activation bits × weights per ns, per µm² |
|---|---|---|---|
| Bit-serial logic, laid out here, shared for area (256 × 64) | 0.143 | 1.82 ns | 3.8 |
| The same, shared for energy | 0.156 | 1.65 ns | 3.9 |
| The same, not shared | 0.175 | 1.64 ns | 3.5 |
| ROM, 16 rows per column (estimate) | 0.099 | 10.7 ns | 0.94 |
| ROM, 64 rows (estimate) | 0.061 | 42.7 ns | 0.39 |
| ROM, 256 rows (estimate) | 0.052 | 171 ns | 0.11 |

- **ROM is denser, and logic is faster by more than ROM is denser.** Per mm² at full speed the logic does about 10× the work of the 64-row ROM and 4× that of the 16-row one.
- **Then heat takes most of that back** (next section). At 0.9 W/mm² the logic does 0.69 in the units of the table when shared for energy, and 0.66 when shared for area. That is 1.8 and 1.7× the 64-row ROM at full speed.
- **The ROM probably cannot run at full speed either.** This is an inference, not a measurement. Its digital readout has two capture registers per column, clocked on every read. In the blocks here a register takes 1.9 fJ per clock, and its share of the clock tree 0.8 fJ. Two of them come to 5.4 fJ per weight and activation bit, or half that if reads for zero bits are skipped. A whole logic neuron takes 1.3 to 1.5 fJ. We found no published energy per read at 7 nm.
- **The area estimate for ROM holds up.** `one_neuron.py` maps the least readout that a 2,560-input neuron needs: 40 columns of 64 rows, one adder tree, one running total. That is 0.024 µm² per weight. With Ankhdjet's 0.027 µm² cell it makes 0.051, before word-line drivers and space for wires.
- **What it means for a real model, as an estimate:** the 2.08 billion ternary weights of BitNet b1.58 2B4T would take about 300 mm² of logic, or 325 mm² shared for energy. With Ankhdjet's figures for the KV cache, attention and overhead, the chip comes to about 390 or 420 mm², against 199 mm² with 64-row ROM. A die can be about 815 mm².
- So for ternary models of a few billion weights, density alone does not force ROM. Well beyond that, it does.

## Heat

Energy per weight for each activation bit, from a gate-level simulation with cell and wire delays, random activations, 0.7 V:

| Block | Without glitches | With glitches | At 1 GHz |
|---|---|---|---|
| One bit per clock, adders only, 128 × 64 | 0.65 fJ | 0.84 fJ | 5.9 W/mm² |
| The same, shared for area | 0.59 fJ | 1.01 fJ | 9.2 W/mm² |
| The same, shared for energy | 0.63 fJ | 0.92 fJ | 7.8 W/mm² |
| Whole bit-serial neurons, 128 × 64, not shared | 1.03 fJ | **1.35 fJ** | 6.7 W/mm² |
| The same, shared for area | 0.94 fJ | 1.54 fJ | 9.0 W/mm² |
| The same, shared for energy | 0.99 fJ | 1.40 fJ | 7.9 W/mm² |
| Whole bit-serial neurons, 256 × 64, not shared | 0.97 fJ | 1.32 fJ | 7.5 W/mm² |
| The same, shared for area | 0.84 fJ | 1.37 fJ | 9.6 W/mm² |
| **The same, shared for energy** | 0.89 fJ | **1.31 fJ** | 8.4 W/mm² |
| Four bits per clock, shared sums, adders only, 32 × 64 | 0.51 fJ | 1.05 fJ | 9.7 W/mm² |

- **Logic cannot run at full speed everywhere at once.** An H100 GPU is at about 0.9 W/mm² (700 W on 814 mm²). At that level the whole neurons run at 94 to 134 MHz. Their timing would allow 550 to 730.
- **So the best block is the one with the least energy, unless the die is full.** With 256 inputs, sharing for energy takes as much energy as not sharing, in 11% less area. With 128 inputs not sharing still uses 4% less.
- **Registers are 8 to 15% of a whole neuron's energy**, the clock tree 3 to 7%, and the wires that bring the activations in 4 to 11%.
- **That is still a lot of throughput.** The weights of the 2B model would spend about 22 µJ per token with 8-bit activations: 100 W is 4.6 million tokens per second. Attention and memory are not included.

Earlier versions of this page gave lower figures. They left out the wires that bring the activations in, which the power tool does not count because no cell in the block drives them. They also put glitches at a third of a neuron's energy instead of 40%. The run without delays let the inputs change later than the registers, so two waves went through every tree and only the difference counted as glitches.

## Fewer glitches

A full adder whose inputs arrive at different times flips its outputs several times in one clock, and every flip goes on down the tree. The result is right in the end, and the extra energy is wasted. Two things in the compiler made that worse than it has to be:

- **It had the times wrong.** The trees add the earliest bits first, but they took a full adder's carry and sum for equally slow. In layout the sum takes twice as long. Shared bits come later still, because long wires carry them to many neurons.
- **Shared full adders read each other**, up to four deep. Each level sent its bits to the trees in a later wave.

The trees now use times measured in layout, and end in a chain of the same cells instead of an adder made for speed. `--share-adders energy` builds a full adder once only if three neurons need it, and never lets one read another. Whole bit-serial neurons, all measured with the same script:

| Block | µm² per weight | Energy | Of it wasted |
|---|---|---|---|
| 128 × 64, shared, before | 0.173 | 1.56 fJ | 0.62 fJ |
| New trees, shared for area | 0.170 | 1.54 fJ | 0.59 fJ |
| **New trees, shared for energy** | 0.178 | **1.40 fJ** | **0.42 fJ** |
| 128 × 64, not shared, before | 0.204 | 1.37 fJ | 0.34 fJ |
| New trees | 0.201 | 1.35 fJ | 0.32 fJ |
| 256 × 64, shared, before | 0.146 | 1.40 fJ | 0.57 fJ |
| New trees, shared for area | 0.143 | 1.37 fJ | 0.53 fJ |
| **New trees, shared for energy** | 0.156 | **1.31 fJ** | **0.42 fJ** |

"Before" is commit 7495547, with today's `power.py`.

- **Most of the gain comes from sharing less.** It takes 7% more cell area. The new trees alone save 1 to 2%, which is about as much as two placements of the same netlist can differ, so that part is not certain.
- **The bare adders get slower.** The chain at the end costs the unshared 128 × 64 block 13% of its speed (1.11 to 1.25 ns). Heat already keeps these blocks at a fifth of the speed they could run at.
- **A quarter to a third of the energy is still wasted.** Activations arrive at the start of the clock, the running total with them, and shared bits and carries later. Inverter pairs that hold early bits back helped by about as much as they cost in area, so they are not in the compiler. Registers inside the trees do not pay: with its share of the clock tree one takes 2.7 fJ per clock, twice what a whole weight takes.

## Sharing sums of three

Shared sums of two save nothing on one-bit activations, because two bits add up to a two-bit value. Three do too, so one full adder in front of the neurons replaces one in every neuron that adds the same three bits. The compiler does this with `--share-adders` ([ouroboros/lower/triples.py](../../ouroboros/lower/triples.py)). One activation bit per clock, adders only, shared for area, densest version of each that was tried and fits:

| Block (inputs × neurons) | Full adders | No sharing | Shared | Saves | Delay |
|---|---|---|---|---|---|
| Ternary, 128 × 64 | 4,504 → 3,233 | 0.142 µm² (88% fill) | 0.110 µm² (85%) | 22% | 1.25 → 1.33 ns |
| Ternary, 64 × 128 | 4,185 → 2,861 | 0.140 µm² (88%) | **0.108 µm² (85%)** | **22%** | 1.03 → 1.36 ns |
| Ternary, 64 × 256 | 5,575 with sharing | not laid out | 0.122 µm² (74%) | | 1.67 ns |
| 4-bit, 64 × 64 | 3,451 → 2,639 | 0.221 µm² (88%) | 0.187 µm² (84%) | 16% | 1.12 → 1.32 ns |

- **The wires fit, but only in blocks of this size.** The shared blocks in the table use 51 to 69% of the routing tracks, the unshared ones 40 to 46%. A shared 128 × 128 block at 82% fill wants 91% and does not fit (9,592 overflows). As with sums of two, 128 neurons is the best width so far, here with 64 inputs.
- **Buffers eat part of the gain.** A full adder's output is weak, and a shared one feeds up to 16 others in the 64 × 128 block. Placement adds 12% cell area to that block, mostly buffers, and 6% to the unshared one.
- **It costs speed.** The sums get deeper. The unshared blocks aimed at 0.8 ns and the shared ones at 1.2 to 1.4 ns. With 0.8 ns as the target the shared blocks grew until they no longer fit at 88%.
- **It costs energy.** The shared block does the same work with fewer adders, but its bits arrive at more different times, so it glitches more. Sharing for energy instead wins back part of that ([Fewer glitches](#fewer-glitches)). A register or latch on every shared wire would stop that. By count that is 805 of them in the 64 × 128 block, 0.22 to 0.29 µm² each, which is most or all of what sharing saves.
- On wider activations it adds little to shared sums of two: 1 to 2% fewer transistors on the digit models ([docs/measurements.md](../../docs/measurements.md)).

## Limits

- **Most rows stop at global routing, and the densest shared blocks do not survive the step after it.** Detailed routing draws every wire and checks it against the design rules:

  | Block | Fill | Rule violations left | Slower than its global route |
  |---|---|---|---|
  | 1 bit, 32 × 64, no sharing | 85% | 0 | 0.3% |
  | 1 bit, 64 × 128, no sharing | 88% | 0 | 5% |
  | 4 bits, 32 × 64, shared sums | 85% | 0 | 8% |
  | 4 bits, 32 × 128, shared sums | 85% | **71** | 10% |
  | 1 bit, 64 × 128, shared full adders | 85% | **105** | 9% |
  | Bit-serial neurons, 128 × 64, shared for area | 78% | 0 | 4% |
  | Bit-serial neurons, 128 × 64, shared for energy | 84% | 0 | −1% |
  | **Bit-serial neurons, 256 × 64, shared for energy, M2 to M9** | **78%** | **0** | 3% |

  All but the last two rows were routed with the compiler as it was before [Fewer glitches](#fewer-glitches). The two that failed stopped after 20 passes, with the count still falling. Of these, 36 and 32 are on M1, and every one of them is between the two outputs of one full adder, whose pins sit side by side. The rest are crowded spots on M2 to M4. So the densest shared blocks of bare adders are what global routing allows, and a clean one needs somewhat more room. We have not measured how much. **For whole neurons the densest block that routed clean is 0.163 µm² per weight** (256 inputs, 22 passes). The denser 256-input blocks (0.143 and 0.156 µm²) have not been shown to: an earlier 84% version still had 19,980 violations after 4 passes, when we stopped it, and the two clean ones shared for energy had 2,627 and 444 by then.
- Random weights, not trained ones. The 40% zeros are an assumption.
- ASAP7 is a predictive academic library. No foundry process has these exact numbers.
- Only the bit-serial blocks have registers. In the others, delays of 1.0 to 1.9 ns are for the whole tree in one clock.
- **No block holds a whole neuron of a large layer.** A 2,560-input neuron spans ten blocks of 256, whose sums must be added across them. Those adders are not laid out. Each block here has a full set of registers, which is about what a chain of blocks would need, so we expect them to cost little on top. That is a guess, not a measurement.
- A single placement per case. Steps in fill are coarse, so "densest that fits" is a lower bound on density.
- Energy is for random activations. Trained networks have more zeros, which should lower it.
