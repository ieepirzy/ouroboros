# Experiment: laying out one block of a wide layer at 7 nm

Run on 2026-12-22. Two questions were open after the sharing pass (`OPT-02`). Do the wires that carry shared sums to many neurons eat what sharing saves? And is logic dense enough to hold a language model, or does that take ROM?

**Short answers.** Sharing survives layout up to 128 neurons and starts to lose at 256, so a wide layer should share in groups of about 128. One-bit-serial logic takes 0.111 µm² per ternary weight when full adders are shared too, 1.1× a placed ROM. That is enough for a 2-billion-weight model on one die. Heat becomes a limit long before wires do, and sharing full adders makes it worse.

## How to run it

```sh
nix develop .#layout                                        # the usual tools and OpenROAD
experiments/wide-layer-layout/fetch.sh                      # ASAP7 cell library, about 45 MB
python experiments/wide-layer-layout/run.py --neurons 16    # one block, under a minute
xargs -P2 -L1 python experiments/wide-layer-layout/run.py --threads 1 < experiments/wide-layer-layout/cases.txt    # all, up to an hour
python experiments/wide-layer-layout/power.py experiments/wide-layer-layout/out/ternary_b1_128x64_s0_u88
python experiments/wide-layer-layout/power.py experiments/wide-layer-layout/out/ternary_b1_128x64_s0_u85_t
```

A block is a few dozen inputs read by many neurons. A real layer is that block repeated along its inputs, so the block's outputs are partial sums. Weights are random: ternary with 40% zeros, or 4-bit Gaussian. The compiler lowers the block with `adders="cells"`, Yosys maps it to ASAP7 (a predictive 7 nm library) and OpenROAD places and routes it on metal layers M2 to M7. The hardware is checked against the golden model before mapping, on 200 random inputs. `power.py` checks the placed gates again, on 100.

"Fits" means that global routing ends with no overflow. "Fill" is the cell area after synthesis over the area of the block.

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

The densest form is one activation bit per clock:

| | µm² per ternary weight | What the figure is |
|---|---|---|
| Logic, one bit per clock, 64 inputs × 128 neurons | 0.142 | Placed and routed, 88% fill |
| **The same with shared full adders** | **0.111** | Placed and globally routed, 85% fill |
| Mask ROM, 655,360 weights with readout | 0.098 | Placed and clocked, published by [Ankhdjet](https://github.com/mpai17/ankhdjet) |
| Mask ROM, 64-row fabric of a whole model | 0.062 | Model estimate, derived from the same source |

4-bit weights in logic, one bit per clock, take 0.193 µm² each with shared full adders (64 × 64).

- **Logic is 1.1× the size of the placed ROM, and 1.8× the estimate.** It reads every weight on every clock. A 64-row ROM reads each weight once in 64 clocks.
- **What that means for a real model, as an estimate:** the 2.08 billion ternary weights of BitNet b1.58 2B4T would take 230 mm² of logic. With Ankhdjet's figures for the KV cache, attention and overhead, the whole chip comes to about 310 mm², against 199 mm² with ROM. A die can be about 815 mm².
- **Not in the 0.111:** registers, the accumulator of each neuron and the adders that join blocks. Counted by hand they add about 0.036 µm² per weight, which makes the chip about 395 mm². Nobody has laid that out.
- So for ternary models of a few billion weights, density alone does not force ROM. Well beyond that, it does.

## Heat

Energy per weight for each activation bit, from a gate-level simulation with cell and wire delays, random activations, 0.7 V:

| Block | Without glitches | With glitches | At 1 GHz |
|---|---|---|---|
| One bit per clock, 128 × 64 | 0.49 fJ | 0.65 fJ | 4.6 W/mm² |
| The same with shared full adders | 0.52 fJ | 0.99 fJ | 8.7 W/mm² |
| Four bits per clock, shared, 32 × 64 | 0.47 fJ | 1.07 fJ | 9.4 W/mm² |

- **Logic cannot run at full speed everywhere at once.** An H100 GPU is at about 0.9 W/mm² (700 W on 814 mm²). At that level the one-bit block runs at about 200 MHz, and at about 100 MHz with shared full adders.
- **So sharing full adders trades energy for area.** It helps a model fit on the die. Once heat sets the speed, the block without it does more work per second, on 26% more silicon.
- **That is still a lot of throughput.** The weights of the 2B model would spend about 11 µJ per token with 8-bit activations: 100 W is 9 million tokens per second. With shared full adders it is 16.5 µJ and 6 million. Attention, memory, registers and the clock are not included.
- **About half the energy of the shared blocks is glitches:** adders that switch several times before their inputs settle. Registers in the middle of the tree would stop many of them.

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
- **It costs energy.** The shared block does the same work with fewer adders, but its bits arrive at more different times, so it glitches more (see Heat). A register or latch on every shared wire would stop that. By count that is 805 of them in the 64 × 128 block, 0.22 to 0.29 µm² each, which is most or all of what sharing saves.
- On wider activations it adds little to shared sums of two: 1 to 2% fewer transistors on the digit models ([docs/measurements.md](../../docs/measurements.md)).

## Limits

- **Most rows stop at global routing.** Two blocks went through detailed routing (`--adders tree --stop detailed`, 32 inputs × 64 neurons, 85% fill): one bit without sharing, and four bits with it. Both finished with zero rule violations, 0.3% and 8% slower than the global route predicted. The densest blocks in the tables are not confirmed that way yet.
- Random weights, not trained ones. The 40% zeros are an assumption.
- ASAP7 is a predictive academic library. No foundry process has these exact numbers.
- Blocks without registers. Delays of 0.9 to 1.7 ns are for the whole tree in one clock.
- A single placement per case. Steps in fill are coarse, so "densest that fits" is a lower bound on density.
- Energy is for random activations. Trained networks have more zeros, which should lower it.
