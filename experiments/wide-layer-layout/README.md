# Experiment: laying out one block of a wide layer at 7 nm

Run on 2026-12-22. Two questions were open after the sharing pass (`OPT-02`). Do the wires that carry shared sums to many neurons eat what sharing saves? And is logic dense enough to hold a language model, or does that take ROM?

**Short answers.**

- Sharing survives layout up to 128 neurons and starts to lose at 256, so a wide layer should share in groups of about 128.
- A whole bit-serial neuron, with its registers, running total and clock tree, takes **0.146 µm² per ternary weight**. That is about 2.4× the best estimate for ROM, and still puts a 2-billion-weight model on one die.
- It uses every weight in every clock, where a 64-row ROM uses each once in 64. At full speed that is about 10× the ROM's work per mm².
- Heat does not allow full speed. At the heat density of a GPU the logic does 1.7 to 1.9× the work per mm² of a ROM that could keep its speed, and that ROM probably cannot. So the next gain is energy, not area.

## How to run it

```sh
nix develop .#layout                                        # the usual tools and OpenROAD
experiments/wide-layer-layout/fetch.sh                      # ASAP7 cell library, about 45 MB
python experiments/wide-layer-layout/run.py --neurons 16    # one block, under a minute
xargs -P2 -L1 python experiments/wide-layer-layout/run.py --threads 1 < experiments/wide-layer-layout/cases.txt    # all, one to two hours
python experiments/wide-layer-layout/power.py experiments/wide-layer-layout/out/ternary_b1_128x64_s0_u88
python experiments/wide-layer-layout/power.py experiments/wide-layer-layout/out/ternary_b1_128x64_s0_u85_t
python experiments/wide-layer-layout/power.py experiments/wide-layer-layout/out/ternary_b8_128x64_s0_u84_t_serial
python experiments/wide-layer-layout/one_neuron.py          # a neuron of 2,560 inputs, and a ROM's readout for one
```

Add `--serial` for whole bit-serial neurons (`--bits` is then the number of clocks per input).

A block is a few dozen inputs read by many neurons. A real layer is that block repeated along its inputs, so the block's outputs are partial sums. Weights are random: ternary with 40% zeros, or 4-bit Gaussian. The compiler lowers the block with `adders="cells"`, Yosys maps it to ASAP7 (a predictive 7 nm library) and OpenROAD places and routes it on metal layers M2 to M7. The hardware is checked against the golden model before mapping, on 200 random inputs. `power.py` checks the placed gates again, on 100 (10 for bit-serial blocks).

"Fits" means that global routing ends with no overflow. Detailed routing is stricter, and only a few blocks went through it (see [Limits](#limits)). "Fill" is the cell area after synthesis over the area of the block.

## Do wires kill sharing?

Ternary weights, 4-bit activations, 32 inputs. First, all at 70% fill, to see what widening does to the wires:

| Neurons | Tracks used, no sharing | Tracks used, shared | Area per weight, no sharing | Area per weight, shared |
|---|---|---|---|---|
| 16 | 26% | 27% | 0.742 µm² | 0.643 µm² |
| 64 | 32% | 44% | 0.712 µm² | 0.557 µm² |
| 128 | 40% | 60% | 0.720 µm² | 0.528 µm² |
| 256 | 43% | **82%, does not fit** | 0.724 µm² | (0.498 µm²) |

Then the densest version of each that was tried and fits:

| Neurons | No sharing | Shared | Sharing saves |
|---|---|---|---|
| 64 | 0.586 µm² (85% fill) | 0.457 µm² (85%) | 22% |
| 128 | 0.591 µm² (85%) | **0.434 µm² (85%)** | **27%** |
| 256 | 0.595 µm² (85%) | 0.562 µm² (62%) | 6% |

- **Sharing does not die, it has a best size.** Up to 128 neurons the wires fit and the saving is real. At 256 the block must be spread out to make room for them, and most of the saving is gone.
- **Little is lost by stopping there.** Going from 128 to 256 neurons removes only 5% more adder bits. A layer with thousands of neurons can be cut into groups of 128 that share among themselves.
- **Two more metal layers move the limit.** With M8 and M9 the shared 256-neuron block fits at 70% fill, at 0.498 µm². Those layers are then not free for wires that cross the block.
- Without sharing, wires are not a problem at any of these sizes.

## Is logic dense enough?

The densest form takes one activation bit per clock. First only the adders, without registers:

| Adders alone, ternary weights | µm² per weight |
|---|---|
| 64 inputs × 128 neurons | 0.142 (88% fill) |
| **The same with shared full adders** | **0.111** (85%) |

4-bit weights take 0.193 µm² each with shared full adders (64 × 64).

### A whole bit-serial neuron

`--serial` lays out what `lower_serial` generates: the adders, a register for each neuron's running total, one for the bits that leave it, and a clock tree. Ternary weights, 8-bit activations, shared full adders:

| Inputs × neurons | Metal | Densest fill that fits | µm² per weight | One clock |
|---|---|---|---|---|
| 64 × 64 | M2 to M7 | 84% | 0.225 | 1.39 ns |
| 128 × 64 | M2 to M7 | 84% | 0.173 | 1.56 ns |
| 128 × 128 | M2 to M7 | 78% | 0.185 | 1.63 ns |
| 128 × 128 | M2 to M9 | 82% | 0.176 | 1.56 ns |
| **256 × 64** | **M2 to M9** | **84%** | **0.146** | **1.78 ns** |
| 128 × 64, no shared adders | M2 to M7 | 86% | 0.204 | 1.27 ns |

- **Registers belong to neurons, not to weights.** A neuron has 13 to 15 register bits here, whatever its width. With the adders and gates of the running total that is about 6 µm² of cells per neuron: half of all cells with 64 inputs, a third with 128, a fifth with 256.
- **At the width of a real layer they all but vanish.** One ternary neuron of 2,560 inputs maps to 313 µm² of cells as bare one-bit adders and to 322 µm² as a bit-serial neuron, 3% more. With the requantizer of a hidden layer it is 324 µm². These three are cells of a single neuron after mapping, without sharing or layout (`one_neuron.py`).
- **Wires are what stops wide neurons.** Wire length per weight grows from 9 µm in the 64 × 64 block to 14 µm at 256 × 64. On metal up to M7 the 256-input block does not fit at 78% fill, and at 72% it still has one spot over capacity, so it is no denser than 128 inputs. With M8 and M9 it fits at 84%. Those layers are then not free for wires that cross the block. Blocks of 512 inputs did not fit at the fills we tried (66% up to M7, 74% and 64% up to M9). We stopped the router while it was still working on them.
- With 128 inputs one clock is 0.2 ns longer than what the bare adders need. A matrix product with 8-bit activations takes 8 clocks.

### Against ROM

[Ankhdjet](https://github.com/mpai17/ankhdjet) publishes figures for mask ROM at 7 nm. **None of them is a drawn cell.** Its block of 655,360 weights is placed and clocked, but the ROM inside is a black box whose cell area (0.070 µm² per weight) is an estimate. With its margins the block comes to 0.098 µm². Around it are a row counter and result registers, and no accumulators. The figures below come from its whole-model estimate instead, which does charge for sense circuits and accumulators. We took out the KV cache, attention and 12% die overhead.

| Ternary weights | µm² per weight | Each weight is used every | Activation bits × weights per ns, per µm² |
|---|---|---|---|
| Bit-serial logic, laid out here (256 × 64) | 0.146 | 1.78 ns | 3.9 |
| The same without shared adders (128 × 64) | 0.204 | 1.27 ns | 3.9 |
| ROM, 16 rows per column (estimate) | 0.099 | 10.7 ns | 0.94 |
| ROM, 64 rows (estimate) | 0.061 | 42.7 ns | 0.39 |
| ROM, 256 rows (estimate) | 0.052 | 171 ns | 0.11 |

- **ROM is denser, and logic is faster by more than ROM is denser.** Per mm² at full speed the logic does about 10× the work of the 64-row ROM and 4× that of the 16-row one.
- **Then heat takes most of that back** (next section). At 0.9 W/mm² the logic does 0.67 in the units of the table, or 0.75 without shared adders. That is 1.7 to 1.9× the 64-row ROM at full speed.
- **The ROM probably cannot run at full speed either.** This is an inference, not a measurement. Its digital readout has two capture registers per column, clocked on every read. In the blocks here a register takes 1.9 fJ per clock, and its share of the clock tree 0.8 fJ. Two of them come to 5.4 fJ per weight and activation bit, or half that if reads for zero bits are skipped. A whole logic neuron takes 1.2 to 1.5 fJ. We found no published energy per read at 7 nm.
- **The area estimate for ROM holds up.** `one_neuron.py` maps the least readout that a 2,560-input neuron needs: 40 columns of 64 rows, one adder tree, one running total. That is 0.025 µm² per weight. With Ankhdjet's 0.027 µm² cell it makes 0.052, before word-line drivers and space for wires.
- **What it means for a real model, as an estimate:** the 2.08 billion ternary weights of BitNet b1.58 2B4T would take about 304 mm² of logic. With Ankhdjet's figures for the KV cache, attention and overhead, the chip comes to about 400 mm², against 199 mm² with 64-row ROM. A die can be about 815 mm².
- So for ternary models of a few billion weights, density alone does not force ROM. Well beyond that, it does.

## Heat

Energy per weight for each activation bit, from a gate-level simulation with cell and wire delays, random activations, 0.7 V:

| Block | Without glitches | With glitches | At 1 GHz |
|---|---|---|---|
| One bit per clock, adders only, 128 × 64 | 0.49 fJ | 0.65 fJ | 4.6 W/mm² |
| The same with shared full adders | 0.52 fJ | 0.99 fJ | 8.7 W/mm² |
| Whole bit-serial neurons, shared full adders, 128 × 64 | 1.01 fJ | 1.50 fJ | 8.7 W/mm² |
| **The same, 256 × 64** | 0.87 fJ | **1.34 fJ** | 9.2 W/mm² |
| Whole bit-serial neurons, no shared adders, 128 × 64 | 0.99 fJ | 1.21 fJ | 5.9 W/mm² |
| Four bits per clock, shared, adders only, 32 × 64 | 0.47 fJ | 1.07 fJ | 9.4 W/mm² |

- **Logic cannot run at full speed everywhere at once.** An H100 GPU is at about 0.9 W/mm² (700 W on 814 mm²). At that level the whole neurons run at about 100 MHz, or 150 MHz without shared adders. Their timing would allow 560 to 790.
- **So sharing full adders trades energy for area.** It helps a model fit on the die. Once heat sets the speed, whole neurons without it do 24% more work per mm² than the same block with it.
- **Glitches are a third of a whole neuron's energy with shared adders, and a fifth without.** A full adder's output often switches several times in one clock, because its inputs arrive at different times. The result is right in the end, and the extra switching is wasted. Registers are 9 to 17% and the clock tree 3 to 7%.
- **That is still a lot of throughput.** The weights of the 2B model would spend about 22 µJ per token with 8-bit activations: 100 W is 4.5 million tokens per second. Attention and memory are not included.

## Sharing sums of three

Shared sums of two save nothing on one-bit activations, because two bits add up to a two-bit value. Three do too, so one full adder in front of the neurons replaces one in every neuron that adds the same three bits. The compiler does this with `--share-adders` ([ouroboros/lower/triples.py](../../ouroboros/lower/triples.py)). One activation bit per clock, densest version of each that was tried and fits:

| Block (inputs × neurons) | Full adders | No sharing | Shared | Saves | Delay |
|---|---|---|---|---|---|
| Ternary, 128 × 64 | 4,380 → 3,109 | 0.144 µm² (88% fill) | 0.114 µm² (85%) | 21% | 1.11 → 1.33 ns |
| Ternary, 64 × 128 | 3,988 → 2,664 | 0.142 µm² (88%) | **0.111 µm² (85%)** | **22%** | 0.92 → 1.29 ns |
| Ternary, 64 × 256 | 7,939 → 5,187 | not laid out | 0.119 µm² (78%) | | 1.51 ns |
| 4-bit, 64 × 64 | 3,308 → 2,496 | 0.228 µm² (88%) | 0.193 µm² (84%) | 15% | 1.04 → 1.29 ns |

- **The wires fit, but only in blocks of this size.** The shared blocks in the table use 49 to 70% of the routing tracks, the unshared ones about 40%. A shared 128 × 128 block at 82% fill wants 86% and does not fit (2,867 overflows). As with sums of two, 128 neurons is the best width so far, here with 64 inputs.
- **Buffers eat part of the gain.** A full adder's output is weak, and a shared one feeds up to 16 others in the 64 × 128 block. Placement adds 12% cell area to that block, mostly buffers, and 5% to the unshared one.
- **It costs speed.** The sums get deeper. The unshared blocks aimed at 0.8 ns and the shared ones at 1.2 to 1.4 ns. With 0.8 ns as the target the shared blocks grew until they no longer fit at 88%.
- **It costs energy.** The shared block does the same work with fewer adders, but its bits arrive at more different times, so it glitches more (see [Heat](#heat)). A register or latch on every shared wire would stop that. By count that is 805 of them in the 64 × 128 block, 0.22 to 0.29 µm² each, which is most or all of what sharing saves.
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

  The last two stopped after 20 passes, with the count still falling. Of these, 36 and 32 are on M1, and every one of them is between the two outputs of one full adder, whose pins sit side by side. The rest are crowded spots on M2 to M4. So 0.434 and 0.111 µm² per weight are what global routing allows. A clean block needs somewhat more room, and we have not measured how much. The bit-serial blocks have not been through this step yet.
- Random weights, not trained ones. The 40% zeros are an assumption.
- ASAP7 is a predictive academic library. No foundry process has these exact numbers.
- Only the bit-serial blocks have registers. In the others, delays of 0.9 to 1.7 ns are for the whole tree in one clock.
- **No block holds a whole neuron of a large layer.** A 2,560-input neuron spans ten blocks of 256, whose sums must be added across them. Those adders are not laid out. Each block here has a full set of registers, which is about what a chain of blocks would need, so we expect them to cost little on top. That is a guess, not a measurement.
- A single placement per case. Steps in fill are coarse, so "densest that fits" is a lower bound on density.
- Energy is for random activations. Trained networks have more zeros, which should lower it.
