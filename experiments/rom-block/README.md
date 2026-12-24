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
- **SPICE runs at the typical corner only.** The latch opens after a fixed number of gate delays. A real chip needs margin for variation there, which costs speed. With 16 rows the latch opens about 1 ps before the slowest bit line settles, so that one has none.
- Global routing with no overflow on M2 to M9, as for the best logic blocks. Detailed routing was not run. We did not search for the densest fill that still fits, so somewhat denser ROM blocks may.
- Random weights, one placement per case, and a predictive library that no foundry has.
- The logic block spans 256 inputs, the ROM neurons up to 2,560. Joining ten logic blocks takes extra adders, which are not included.
- Attention, the KV cache and everything else on a chip are not included. They count the same for both.
