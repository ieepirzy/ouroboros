# Experiment: the same layer with its weights in mask ROM

Run on 2026-12-22. [wide-layer-layout](../wide-layer-layout/README.md) lays out ternary neurons whose weights are logic. It could only compare them with published estimates for ROM, which say nothing about energy. Here the ROM is ours: drawn, simulated in SPICE, and laid out with the same adders, cell library and tools.

**Short answers.** Ternary weights, 8-bit activations, one activation bit per clock, whole neurons with running totals and clock tree:

| Block | µm² per weight | One clock | Each weight is used every | Energy per weight and activation bit |
|---|---|---|---|---|
| **Logic**, 256 inputs × 64 neurons, shared for energy | 0.156 | 1.65 ns | 1.65 ns | **1.31 fJ** |
| ROM, 16 rows | 0.108 | 1.61 ns | 26 ns | 6.9 fJ |
| **ROM, 64 rows** | **0.0385** | 1.77 ns | 113 ns | **7.8** fJ |
| ROM, 256 rows | 0.0217 | 1.40 ns | 359 ns | 15.7 fJ |

- **ROM is 4× denser than logic with 64 rows, and 7× with 256.** That is denser than the published estimate (0.061 µm² with 64 rows).
- **It takes 6× the energy for the same work.** With 256 rows it takes 12×.
- **The reason is adders, not the memory.** A ROM can hold any weight, so every weight it reads sends two bits to the adders. Logic knows its weights. Zeros cost nothing, a sign is part of the wiring, and neurons share sums. That comes to 2.0 full adders per weight read, against 0.48.
- **So neither wins outright.** ROM is how to fit more weights on a die. Logic is how to get more work out of a watt. [Which one, when](#which-one-when) puts numbers on it.

## How to run it

```sh
nix develop .#rom                                       # the usual tools, OpenROAD and Xyce
pip install klayout                                     # for cell.py and its tests
experiments/wide-layer-layout/fetch.sh                  # ASAP7 cell library, about 45 MB
experiments/rom-block/fetch.sh                          # transistor models and extracted cells, about 11 MB
cd experiments/rom-block
python cell.py                                          # draw an array, check it, read the weights back
pytest test_cell.py                                     # deliberate drawing mistakes, all caught
python read.py                                          # SPICE; writes timing.json, which is also in the repository
python block.py --rows 16 --inputs 640 --utilization 74 --period-ns 1.4 --max-layer M9
python block.py --rows 64 --utilization 66 --period-ns 1.4 --max-layer M9 --across 8
python block.py --rows 256 --utilization 88 --period-ns 1.4 --max-layer M9
python energy.py out/rom_r64_2560x64_u66_M9_a8
```

A layout takes 3 to 10 minutes and `energy.py` 2 to 9.

## The block

**The array.** One transistor per weight. A via connects its drain to the neuron's plus bit line, to its minus bit line, or to neither. Its gate is a word line, shared by the 64 neurons of the array. The bit lines are charged while the clock is low. When it rises, one word line goes high if its activation bit is 1, and the bit lines with a transistor there fall.

**The readout is digital.** There is no sense amplifier. Each bit line ends in a keeper, an inverter and a latch. The latch opens some gate delays after the clock, when the slowest bit line has settled, and holds its value until the next one. An earlier version without latches returned to zero after every read, which made every adder switch twice. It took about 10.9 fJ with 64 rows, and is not in the repository.

**The neurons.** For 2,560 inputs there are 40 arrays of 64 rows side by side. Each neuron adds 40 plus and 40 minus bits per clock and keeps a running total, with the same adder trees as the logic blocks. After 64 clocks it moves on to the next activation bit. The 16-row block has 640 inputs, so that all of them add equally many bits.

| Where the area goes | 16 rows | 64 rows | 256 rows |
|---|---|---|---|
| The transistors that hold weights | 6% | 18% | 31% |
| Word-line drivers, latches and the rest of the arrays | 28% | 26% | 22% |
| Adders, registers, clock tree | 48% | 37% | 40% |
| Empty | 18% | 19% | 7% |

The weight itself takes 81 × 81 nm, 0.0068 µm² with its share of the ground lines.

## Where the energy goes

Per weight and activation bit, random activations and weights, 40% zeros, 0.7 V. From a simulation of the placed gates with all delays, so glitches count:

| | Logic, 256 × 64 | ROM, 16 rows | ROM, 64 rows | ROM, 256 rows |
|---|---|---|---|---|
| Adders and other gates | 1.06 fJ | 4.32 | 4.63 | 7.67 |
| Registers | 0.11 | 0.61 | 0.65 | 2.35 |
| Clock tree | 0.05 | 0.36 | 0.40 | 1.62 |
| Bringing the activations in | 0.09 | 0.02 | 0.02 | 0.01 |
| Reading: drivers and word lines | | 0.44 | 0.51 | 0.74 |
| Reading: bit lines and latches | | 0.77 | 1.14 | 2.68 |
| Wires from the arrays to the adders | | 0.43 | 0.50 | 0.66 |
| **Total** | **1.31** | **6.9** | **7.8** | **15.7** |
| Of it wasted on glitches | 0.42 | 2.3 | 2.4 | 4.5 |

- **An adder costs the same in both.** Per full adder and clock, gates take 2.2 fJ in the logic block and 2.2 to 2.3 in the ROM blocks with 16 and 64 rows. ROM needs four times as many.
- **Reading the memory is a fifth of the total.** A better cell or a sense amplifier would act on that fifth only.
- **Removing every glitch would not close the gap.** The 64-row ROM would still take 5.4 fJ.
- **More rows cost energy.** With 256 rows a neuron of 2,560 inputs adds only 10 weights per clock, and its running total is shared by those 10. The bit lines are longer too. Wider layers would do better.

## Which one, when

Work is activation bits × weights per ns, per µm². 0.9 W/mm² is about what an H100 GPU runs at.

| | Work at full speed | Heat at full speed | Work at 0.9 W/mm² |
|---|---|---|---|
| Logic, shared for energy | 3.9 | 5.1 W/mm² | 0.69 |
| ROM, 16 rows | 0.36 | 2.5 W/mm² | 0.13 |
| ROM, 64 rows | 0.23 | 1.8 W/mm² | 0.115 |
| ROM, 256 rows | 0.13 | 2.0 W/mm² | 0.057 |

As an estimate for the 2.08 billion ternary weights of BitNet b1.58 2B4T, counting only the weights and their adders:

| | Area | Energy per token | Tokens per second at 0.9 W/mm² |
|---|---|---|---|
| Logic, shared for energy | 325 mm² | 22 µJ | 13 million |
| ROM, 64 rows | 80 mm² | 131 µJ | 0.55 million |
| ROM, 256 rows | 45 mm² | 262 µJ | 0.16 million |

- **ROM is limited by heat too.** At full speed all three depths are above 0.9 W/mm². A faster clock, for example with registers between the arrays and the adders, would gain nothing.
- **ROM with 16 rows has no use.** It saves 30% of the area for five times the energy.
- **Logic if the model fits on the die and is kept busy.** It does about six times the work of 64-row ROM per watt, and at the heat limit about six times per mm².
- **ROM if the model does not fit, or is mostly idle.** A die of 815 mm² holds about 5 billion weights in logic if nothing else is on it, and 21 billion in 64-row ROM.
- **Mixture-of-experts models want both.** An expert that is rarely used takes area all the time and energy only when it runs. That is an inference. [expert-placement](../expert-placement/README.md) is a first model of it, with made-up usage. For a model that barely fits on its die it does not hold: there, [ROM for everything](../qwen4-on-a-chip/README.md) is the better use of the area.

## Several matrices on one set of adders

Added on 2026-12-24. A model with experts uses few of them at a time, so most adders above would stand idle. With `--share N`, N matrices have their own arrays and take turns on one set of adders and running totals. Shapes are those of an expert of [Qwen4-35B-A3B](../qwen4-on-a-chip/README.md): 512 or 2,048 inputs, 256 rows, 64 neurons.

| Inputs | Matrices | µm² per weight | Of it arrays | One clock |
|---|---|---|---|---|
| 512 | 1 | 0.0453 | 26% | 1.05 ns |
| 512 | 4 | 0.0212 | 55% | 0.80 ns |
| 512 | 8 | 0.0165 | 70% | 0.84 ns |
| **512** | **16** | **0.0145** | 80% | 0.88 ns |
| 2,048 | 1 | 0.0233 | 50% | 1.39 ns |
| 2,048 | 4 | 0.0158 | 73% | 1.05 ns |
| 2,048 | 8 | 0.0143 | 81% | 0.98 ns |
| **2,048** | **16** | **0.0134** | 86% | 1.16 ns |

- **16 matrices on one set of adders take 1.7 to 3.1 times less area per weight.** The array alone is 0.0116 µm², so little is left to gain beyond that.
- **Merging costs an OR, not a selector.** The arrays not in use get no clock and give zeros. When another matrix takes over, the one before is read once more with every activation at zero, which clears its outputs. That overlaps with the first read of the new one and costs no time.
- **It is faster than one matrix alone**, because a register now stands between the arrays and the adders. The cells allow the clocks above, and the shared blocks with 512 inputs about 0.77 ns if asked for it. The arrays were only simulated at 1.1 ns, with 0.5 ns to charge the bit lines, so nothing here shows that they work faster than that.
- **It costs energy.** Per weight and activation bit, 16 matrices take 24.8 fJ with 2,048 inputs and 37.7 with 512. One matrix alone takes 15.8 and 30.0. More than half of the difference is the added registers and their clock, most of the rest the gates that merge. The heat is spread over more area: 0.45 and 0.63 W/mm² at 1 GHz, against 2.6 for one matrix alone.
- **Wiring decides whether it fits.** At first the large block did not route. Synthesis had merged arrays that stand far apart, and cells could not move between the channels. Now neighbours are merged first, and a band of cells across the middle joins the channels.

```sh
python block.py --rows 256 --inputs 512 --share 16 --utilization 85 --period-ns 1.1 --max-layer M9
python block.py --rows 256 --inputs 2048 --share 16 --utilization 62 --period-ns 1.1 --max-layer M9
# the others: 512 inputs, 4 and 8 matrices at 85 and 88; 2,048 inputs, 4 and 8 matrices at 82 and 72
pytest test_block.py     # mistakes made on purpose in the shared hardware, all noticed; needs only Icarus
```

The simulation runs every matrix in turn against its own golden result, straight after another one, from arrays whose outputs are unknown at power-up. The placed gates of the two blocks with 16 matrices were simulated too, two of their matrices each, with and without delays.

## Whole activations at once

Added on 2026-12-24. The blocks above take one activation bit per clock, so an 8-bit product reads every row 8 times. With `--take 8` each row is read once, and every weight meets the whole activation: gates in front of the adders pick x, its inverse or 0. The array stays the same. 64 neurons, ternary weights:

| Inputs | Rows | Matrices | µm² per weight | One clock | One product, against one bit per clock | Energy per weight and 8-bit activation |
|---|---|---|---|---|---|---|
| 2,048 | 256 | 1 | 0.0420 | 1.11 ns | 10× faster, 1.8× the area | 53 fJ, not 126 |
| **2,048** | **256** | **16** | **0.0150** | 1.05 ns | **8.8× faster, 1.12× the area** | **65 fJ**, not 198 |
| 512 | 256 | 16 | 0.0160 | 0.84 ns | 8.4× faster, 1.10× the area | 93 fJ, not 302 |
| 2,048 | 64 | 1 | 0.1115 | 1.41 ns | about 10× faster, 2.9× the area | 41 fJ, not 62 |

The one-bit block with 64 rows has 2,560 inputs, so the last comparison is rough.

- **Where matrices share adders, speed is nearly free.** The adders grow about five times, but they are a small part of such a block.
- **It takes less energy too**, 1.5 to 3.3 times. A word line now falls once per activation, not once per activation bit that is 1. An activation of 0 no longer saves a read, so real activations will move these numbers. These are uniform between 0 and 255.
- **It makes the heat denser**, because the same work is done sooner. Busy without a break at their own clocks, the blocks alone make 4.1 to 4.4 W/mm², the shared ones 1.0 and 1.7.
- **Wiring sets the clock with 64 rows.** 32 weights per neuron and clock use 70% of the tracks, and the clock goes from 1.17 ns placed to 1.41 routed. With 8 weights this does not happen.
- **A clock that never stops would cost more than the work.** The clock tree of these blocks alone takes 0.10 to 0.40 W/mm² at 1 GHz, busy or not. Registers add to that. The [switch below](#a-switch-for-the-clock) stops it.

```sh
python block.py --take 8 --rows 256 --inputs 2048 --utilization 85 --period-ns 1.1 --max-layer M9
python block.py --take 8 --rows 256 --inputs 2048 --share 16 --utilization 62 --period-ns 1.1 --max-layer M9
python block.py --take 8 --rows 256 --inputs 512 --share 16 --utilization 85 --period-ns 1.1 --max-layer M9
python block.py --take 8 --rows 64 --inputs 2048 --utilization 76 --period-ns 1.1 --max-layer M9
python energy.py out/<case>       # for each
```

Checked as above: every matrix against its golden result before mapping, one or two random products on the placed gates, with and without delays, and mistakes made on purpose. Three things differ. In the largest shared block the clock reaches some arrays with 162 ps edges, a little beyond the 154 we simulated in SPICE. The gates were simulated at a 4 ns clock, so the clocks above rest on timing analysis. And the registers start from known values, all 0 in one run and all 1 in the other, because the simulator kept one sign bit unknown that does not depend on its start. 2 and 4 bits at once also work, but are not laid out.

## A switch for the clock

Added on 2026-12-25. On a chip that writes one conversation, nearly every block waits nearly all the time. With `--switch`, one clock gate at the input of a block lets the clock through from the start of a product until its last sum is in the totals. Then everything stands still, and the result stays until the next start. The same blocks as above, both ways:

| Inputs | Rows | Matrices | One clock, without and with | Waiting without | Waiting with |
|---|---|---|---|---|---|
| 2,048 | 256 | 1 | 1.11, 1.14 ns | 3.09 W/mm² | 0.0010 W/mm² |
| 2,048 | 256 | 16 | 1.05, 1.10 ns | 0.27 W/mm² | 0.0002 W/mm² |
| 512 | 256 | 16 | 0.84, 0.89 ns | 0.65 W/mm² | 0.0005 W/mm² |
| 2,048 | 64 | 1 | 1.41, 1.31 ns | 3.48 W/mm² | 0.0004 W/mm² |

W/mm² at 1 GHz, without leakage. The gates leak another 0.0002 to 0.0010 W/mm² at 25 °C.

- **A block that waits without a switch takes 26 to 63% of what a busy one takes.** With one matrix it goes on reading row after row. With 16, arrays that are not chosen already get no clock, but registers and clock tree run on.
- **With a switch, one wire and one gate still tick**, 8 to 14 fF. Even the registers that decide when to stop run on the switched clock.
- **It costs little.** A product takes the same number of clocks, and the same energy within 1%. The blocks with 256 rows have the same size, and clocks 3 to 6% longer. With one placement of each, some of that may be chance.
- **The block with 64 rows is 7% larger with a switch**, 0.1192 µm² per weight, and has a shorter clock. As densely filled as the one without, it did not work: its wiring is crowded, and the router led single clock wires around the crowd, over 200 ps too late in the worst case.
- **The switch does not set the clock.** It has to know half a clock ahead whether to open. At 1.1 ns that leaves 157, 33, 213 and 114 ps, in the order of the table.
- **Blocks that share adders must be woken once after power-up.** Each matrix is chosen for one clock, with `start` held, which clears what its arrays give. Without a clock that would not happen.

```sh
python block.py --take 8 --switch ...    # and the options above, with --utilization 70 for 64 rows
python energy.py out/<case>              # also measures a block that waits, with or without a switch
pytest test_block.py -k switch           # mistakes made on purpose in the switch, all noticed
```

`block.py` counts the clocks that a block gets for each product, and there is not one too many. Then it lets the block wait while the inputs go on changing, and checks that the clock stands still and the result is the same afterwards.

## 32 matrices on one set of adders

Added on 2026-12-25. Better weights for Qwen4 need [more ternary digits](../qwen4-on-a-chip/README.md#better-weights), and so more area per expert. Twice as many matrices on the same adders win some of it back. 256 rows, whole activations, with the switch, 64 neurons:

| Inputs | Matrices | µm² per weight | One clock | Energy per weight and 8-bit activation |
|---|---|---|---|---|
| 2,048 | 16 | 0.0150 | 1.10 ns | 64.5 fJ |
| 2,048 | 32 | **0.0136** | 1.15 ns | 69.4 fJ |
| 512 | 16 | 0.0160 | 0.89 ns | 92.6 fJ |
| 512 | 32 | **0.0140** | 0.97 ns | 96.8 fJ |

- **9 and 12% less area per weight**, for clocks 4 and 9% longer and 8 and 5% more energy. The array alone is 0.0116 µm², so 64 matrices would win less.
- **What it costs in speed is mostly not the clock.** Two experts that a token needs at once meet on the same adders more often. `scale.py` counts that.

```sh
python block.py --take 8 --switch --rows 256 --inputs 2048 --share 32 --utilization 62 --period-ns 1.1 --max-layer M9
python block.py --take 8 --switch --rows 256 --inputs 512 --share 32 --utilization 85 --period-ns 1.1 --max-layer M9
```

Checked like the others: every matrix before mapping, two random products on the placed gates.

## What would change the answer

The lever is the number of bits each weight sends to the adders. One way to pull it, not tried here: let a ROM row hold the *sum* of a few weights instead of one weight. The activation bits of four inputs pick one of 15 rows, and what comes out is their sum of four weights in 4 bits, not 8 bits to be added. By count that halves the adders, but the array grows at least 7.5 times, which would about double the block. Pairs of weights save a quarter of the adders for 2.25 times the array. Whether either pays is open.

A lower supply voltage would help both about equally, so it does not change the comparison.

## How it was checked

- **The array.** 26 design rules of ASAP7 on the layers it uses, no violations. The transistors and vias are read back from the drawing and must give the weights that went in. `test_cell.py` breaks each rule on purpose, and makes shorts and gaps, and all are caught. One kind is not: a missing ground via, because its neighbours still connect the line.
- **The circuit.** SPICE with ASAP7's transistor models. The same setup gives the delays of a library inverter within 7% of the library's own table.
- **The hardware.** Before mapping and again after placement, with and without delays, it computes the same numbers as the golden model, for a random input and for the largest one.
- **The power tool.** OpenSTA skips cells whose activity it cannot trace. At first it gave zero for 4,672 of 5,120 adders, because the arrays had no description it understood, and the total looked three times better than it is. `energy.py` now stops if that happens. The logic blocks do not have this problem. A separate count of ½CV² over every wire agrees with the tool within 4%.

## Limits

- **Only the array of weights is drawn.** Word-line drivers, precharge, latches and timing are library cells whose area is counted, at 90% fill. They sit beside the array as empty space of the right size.
- **The array's wires are not extracted.** Their capacitance and resistance per micrometre come from the same layers inside extracted library cells.
- **SPICE reads with a sharp clock edge.** In the largest shared block the clock reaches some arrays with a slow one, 129 ps from 10 to 90%, against 12 in SPICE. In the others it is 34 at most. With 154 ps a read is about 28 ps later than the timing tables say, and inputs must hold longer than the 30 ps we ask for. The layouts have that much to spare, but nothing enforces it.
- **The arrays leak**, about 0.35 µW each at 25 °C, whether they are read or not. That is little next to a busy block and a lot in a chip where most blocks wait. The energies above leave it out.
- **SPICE runs at the typical corner only.** The latch opens after a fixed number of gate delays. A real chip needs margin for variation there, which costs speed. With 16 rows the latch opens about 1 ps before the slowest bit line settles, so that one has none.
- Global routing with no overflow on M2 to M9, as for the best logic blocks. Detailed routing was not run. We did not search for the densest fill that still fits, so somewhat denser ROM blocks may.
- **In the layout with 16 rows one input changes 1.8 ps too early** for the 30 ps that its array asks for. We found this later. `block.py` now ends with an error in such a case.
- Random weights, one placement per case, and a predictive library that no foundry has.
- The logic block spans 256 inputs, the ROM neurons up to 2,560. Joining ten logic blocks takes extra adders, which are not included.
- Attention, the KV cache and everything else on a chip are not included. They count the same for both.
