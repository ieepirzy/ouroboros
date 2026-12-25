# Roadmap

ouroboros grows from the smallest thing that proves the idea toward frontier-scale models. Each phase has exit criteria, and no phase starts before the previous one's exit criteria are met. New ideas go into the [backlog](#backlog), not the current phase.

Requirement IDs refer to [docs/requirements.md](docs/requirements.md).

## Scale ladder

The sizes we climb through, all as logic:

| Step | Weights | What is done at this size |
|---|---|---|
| 1 | About 1,200 (8×8 digit classifier) | Full flow: bit-exact, placed and routed, timed. Phase I |
| 2 | About 100,000 (MNIST MLP) | Synthesis, and layout if the tools cope. Phase I |
| 3 | Hundreds of millions (a small language model) | Whole model emitted and audited against the checkpoint; representative blocks placed and routed; the rest extrapolated. Phase II |
| 4 | A billion and beyond | Later |

Pre-layout gate counts put bit-serial logic at about 30 transistors per ternary weight and about 90 per 4-bit weight. At the transistor count of a current reticle-sized die (53 billion), a 100M-weight ternary model is a small fraction of one die and a billion ternary weights is about half of one. These are weights only and assume logic reaches that density, which is unproven.

---

## Phase 0: Foundations

Settle the decisions everything else depends on before writing compiler code.

- [x] **IR framework decision.** Round-trip a trivial `hw` module from xDSL (Python) through CIRCT's `circt-opt` to SystemVerilog. If it works cleanly, adopt xDSL dialects with a CIRCT backend. If not, fall back to a standalone Python IR with direct SystemVerilog emission. See [docs/architecture.md](docs/architecture.md#ir-framework).
  - [x] Round-trip experiment: passed on a toy design ([experiments/ir-roundtrip](experiments/ir-roundtrip/README.md))
  - [x] Scale probe: Phase I sized designs and a million weights through the same path ([experiments/ir-scale](experiments/ir-scale/README.md))
  - [x] ROM probe: a ROM as a black-box module through the same path ([experiments/ir-rom](experiments/ir-rom/README.md))
  - [x] [ADR 0001](docs/adr/0001-ir-framework.md) accepted 2026-12-14: xDSL dialects with a CIRCT backend
- [x] **Numerics specification** (`NUM-01`–`NUM-03`): integer formats, rounding, saturation, accumulator widths. See [docs/numerics.md](docs/numerics.md). `NUM-04` (nonlinear approximations) is Phase II.
- [x] **Golden model v0**: an executable Python reference implementing the numerics spec for linear layers and ReLU ([ouroboros/golden/](ouroboros/golden/)), matching PyTorch exactly.
- [x] **Reproducible environment** (`CMP-11`): pinned toolchain via Nix ([flake.nix](flake.nix)), and CI that runs the test suite with it.
- [ ] **Project hygiene**: Python package layout, linting and type checking, issue and PR templates.
  - [x] Package layout, linting, unit tests, CI for lint and tests
  - [ ] Type checking; issue and PR templates

**Exit:** the IR decision is recorded, and the golden model matches PyTorch within the documented quantization semantics.

## Phase I: Prototype, a tiny model end to end, in logic

Build the fastest form first: every weight is logic, nothing is stored or fetched. Measure how fast that is and what it costs, after place-and-route, against a conventional design. Denser forms that trade speed for area come later, and are judged against this.

Phase I deliberately ignores how many dies a large model would need, packaging, cost and cooling. It does not ignore wires: every speed and area figure is taken after layout.

**Target model:** an 8×8 handwritten-digit classifier (64 → 16 → 10, about 1,200 weights), small enough to place and route quickly. A small MNIST MLP (around 100k parameters) is the scaling point, taken through synthesis and, if the tools cope, layout.

- [ ] ONNX frontend (`CMP-02`) → Model IR (`CMP-03`) with constants and runtime state separated (`CMP-04`)
- [ ] Quantization to INT8 / INT4 (`CMP-05`), constant folding and zero-weight elimination (`CMP-06`, `OPT-03`)
- [ ] Linear folding: merge everything linear that sits between two nonlinearities into the weights (biases, normalization scales, adapters), where it leaves the numerics exact (`CMP-06`)
- [ ] Hardware IR with a per-layer spatial ↔ temporal mapping choice (`CMP-07`)
- [x] Constant-coefficient arithmetic via canonical signed digit (CSD) shift-add networks (`OPT-01`); shared partial sums (`OPT-02`)
  - [x] CSD shift-add, with each input's shifted copies shared across a layer, and zero weights costing nothing (`OPT-01`, `OPT-03`)
  - [x] Partial sums shared between the neurons of a layer, and within a neuron ([ouroboros/lower/sharing.py](ouroboros/lower/sharing.py), `OPT-02`)
  - [x] Full adders shared between neurons, which also saves on one-bit activations ([ouroboros/lower/triples.py](ouroboros/lower/triples.py), `OPT-02`)
  - [x] Each neuron's sum laid out as an adder tree by the compiler ([ouroboros/lower/tree.py](ouroboros/lower/tree.py))
- [ ] Two lowerings of the same layer, chosen per layer: **fully parallel** (all activation bits at once) and **bit-serial** (one activation bit per clock, one shared accumulator per neuron)
  - [x] Fully parallel, for whole models, bit-exact against the golden model ([ouroboros/lower/parallel.py](ouroboros/lower/parallel.py))
  - [x] Bit-serial, for whole models, bit-exact against the golden model ([ouroboros/lower/serial.py](ouroboros/lower/serial.py))
  - [ ] Choosing between them per layer: one switch for the whole model today
  - [x] One module per neuron, so synthesis and layout can work in pieces
- [x] SystemVerilog emission through CIRCT (`CMP-08`)
- [ ] **Baseline generator** (`BASE-01`): the same model as a conventional SRAM-weights + MAC-array design
- [ ] Verilator + cocotb testbenches, bit-exact against the golden model (`VER-01`, `VER-02`)
  - [x] Bit-exact simulation against the golden model in CI, with Icarus Verilog and a generated test bench (`VER-01`)
  - [ ] Verilator and cocotb (`VER-02`)
- [ ] Yosys synthesis and LibreLane / OpenROAD place-and-route on sky130 (`CMP-10`)
  - [x] Yosys synthesis to generic gates, per neuron: gate counts and logic depth before layout ([docs/measurements.md](docs/measurements.md))
  - [ ] Mapping to the sky130 cell library
  - [ ] Place and route
- [ ] Report comparing area, timing and power for parallel logic, bit-serial logic and the baseline, **after routing**, next to Yosys's pre-routing estimates. Speed is reported as inferences per second from post-route timing
- [ ] A labelled extrapolation from those measurements to larger models. It is a model, and is presented as one

**Exit:** a reproducible chart, from one command, showing parallel logic, bit-serial logic and the baseline after place-and-route, with every design verified bit-exact. This is the first public result.

### Phase I.5: Real hardware

- [ ] Run the Phase I design on an open-toolchain FPGA (Lattice ECP5 / iCE40 with Yosys + nextpnr)
- [ ] Automated design-space exploration over the lowering choice (`OPT-09`, `OPT-10`), with model accuracy as an objective alongside area, power and timing (`QUA-01`)
- [ ] **First silicon:** a small model on a real shuttle (see below)

#### First silicon plan

**Target:** the Phase I classifier (64 → 16 → 10, about 1,200 INT4 weights) as bit-serial logic, with inputs streamed serially through the narrow pin I/O. A small ROM array with shared accumulation has already been taken to an open shuttle by another project (Ankhdjet), so our first chip should show what is ours: weights as logic, next to a conventional baseline.

- [ ] Validate the exact RTL on an iCE40 / ECP5 FPGA board before submitting
- [ ] Put the **hardwired design and the conventional baseline on the same shuttle**, so the comparison is measured on real silicon under identical conditions
- [ ] Expose internal state through a debug/readout path, to support later fault-injection and reliability work
- [ ] Submit to a Tiny Tapeout shuttle (sky130, IHP or GF). Rough estimate from pre-layout gate counts: about 30 tiles for the bit-serial design with 4-bit weights, about 10 with ternary weights, plus the baseline. Expect about a year from submission to chips in hand
- [ ] Alternative for a full die: a wafer.space GF180 run (check current pricing before budgeting)

Area estimates are rough (a sky130 tile is on the order of a thousand gates). Firm numbers come from the Phase I flow.

## Phase II: Small transformers

Autoregressive generation with a small language model, starting at millions of parameters and reaching hundreds of millions (step 3 of the scale ladder), as logic.

- [ ] Mask ROM weight storage as a second way to build a layer (`OPT-04`, `OPT-05`), with a ROM-versus-logic comparison per layer. Needed once a model outgrows what logic alone can hold
- [ ] Op library: RMSNorm / LayerNorm, RoPE, softmax, SwiGLU, multi-head and grouped-query attention
- [ ] Programmable glue unit for weight-free ops (norms, activations, attention scores)
- [ ] State abstraction and a generator for state memories: dynamic KV cache (`CMP-04`)
- [ ] Control abstraction: autoregressive decode loop, sequence-length handling
- [ ] FP8 / FP4 formats
- [ ] Hugging Face importers, one architecture family at a time (`CMP-01`)
- [ ] Host interface: token in, token out; the tokenizer stays off-chip (`IF-01`)
- [ ] Wavefront pipelining for prefill; speculative-decoding support to fill the pipeline during decode
- [ ] Pipeline optimization and timing closure for deep adder trees (`OPT-07`)

**Exit:** a small transformer generates text in simulation and on FPGA, bit-exact against the golden model.

## Milestone: Qwen4-35B at 10,000 tokens per second

[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) on two full-size dies (815 mm² each, 7 nm class), at 10,000 tokens per second for a single conversation. That is the class of speed Taalas reports for smaller models. It is a current open model with 256 experts per layer, so it tests what Phase III needs at a size that is within reach. It sits between the phases: it needs the op library and the ROM backend of Phase II, and the first items of Phase III.

**What is decided.** The dies are cut between layers 20 and 21, so a token crosses once. The KV cache is in HBM beside each die, not on it. Later rounds double the number of parameters each time, with what the round before taught us. Six doublings lead from 35 billion to 2.4 trillion.

**Where it stands.** Weights and the state of one conversation take an estimated 1,152 mm² of the 1,430 that two dies leave for them, and a token takes 100 µs. Of that, 10 µs for attention arithmetic and everything else is a guess. The speed comes from ROM blocks that read whole activations, which are laid out. The matrix products take about 4 W. Waiting blocks would add about 1,600 W, but each has a switch that stops its clock, which leaves 0.4 W and up to about 2 W of leakage. The estimate, how it scales and its limits are in [experiments/qwen4-on-a-chip](experiments/qwen4-on-a-chip/README.md#two-dies-and-beyond).

- [x] Lay out a ROM block whose adders serve several experts. It decides whether the model fits: without sharing it takes over 1,900 mm². [Done](experiments/rom-block/README.md#several-matrices-on-one-set-of-adders) with 4, 8 and 16 experts, 1 to 5% larger than estimated
- [x] Read whole activations instead of one bit at a time. [Done](experiments/rom-block/README.md#whole-activations-at-once): 8 to 10 times faster, for 1.1 times the area where 16 matrices share adders
- [x] A switch that turns off the clock of a block without work. [Done](experiments/rom-block/README.md#a-switch-for-the-clock): a block that waits takes over a thousand times less
- [ ] Attention arithmetic, control and the interfaces to HBM and the other die, in 100 mm² per die and 10 µs per token
- [ ] Weights that this hardware can compute and that lose little: nine levels for the experts, 27 for the rest, one scale per 128 weights, no transform. T-Qwen4's need one and lose about 6 points. [What fits, and what others measured](experiments/qwen4-on-a-chip/README.md#better-weights)
  - [ ] Measure Ternii's nine-level weights with thinking on, beside the original
  - [ ] The same kind of weights in the mix that fits on two dies
- [x] Record which experts are used together, by running the model. [Done](experiments/qwen4-on-a-chip/README.md#which-experts-are-used-together) on six kinds of text: with 16 experts per set of adders a layer needs 1.63 turns, not 1.98
- [x] Lay out blocks with 32 experts per set of adders. [Done](experiments/rom-block/README.md#32-matrices-on-one-set-of-adders): 9 to 12% less area per weight than with 16. By estimate, all expert weights at nine levels fit on two dies only with these
- [x] The same recording on text the model writes itself. [Done](experiments/qwen4-on-a-chip/README.md#when-the-model-writes): sets of experts learned from both need 1.62 turns there and 1.64 in reading
- [ ] Ops: linear attention with a state (Gated DeltaNet), sparse attention, low-rank mixing of residual branches, top-8 routing
- [ ] Token embedding, n-gram table (20 billion parameters, read and never multiplied), KV cache and possibly rarely used experts in memory outside the chip, with an interface to it
- [ ] Rows per bit line and sharing chosen per matrix by the compiler (`OPT-06`, `OPT-09`)
- [ ] One whole layer, bit-exact against the golden model in simulation

**Exit:** every block of the chip laid out, together within two dies, at 10,000 tokens per second by timing analysis, and the model generating text in simulation, bit-exact against the golden model. A fabricated chip is a separate decision that needs a commercial process.

## Phase III: Frontier architectures

Industrial scale. Realistically needs funding and commercial process access.

- [ ] Mixture-of-experts routing and expert parallelism
- [ ] Multi-head latent attention
- [ ] Multi-die partitioning and cross-die execution (`OPT-11`)
- [ ] Metal-layer-only model specialization where the process allows it (`OPT-12`)
- [ ] Programmable LoRA adapters in SRAM
- [ ] Long-context inference; concurrent sessions to fill spatial pipelines
- [ ] Commercial PDK backends (`CMP-09`)
- [ ] Design-for-test: scan chains and ROM self-test (`DFT-01`)

---

## Research tracks

These run alongside the phases and produce results in their own right.

- **Spatial / temporal crossover.** At what model size, process node and concurrency does dissolving weights into logic stop paying off against ROM plus shared compute? First 7 nm layouts of both: [logic](experiments/wide-layer-layout/README.md) and [ROM](experiments/rom-block/README.md). ROM with 64 rows takes a quarter of the area and six times the energy.
- **Physical reality versus logical estimates.** How well do synthesis-level metrics predict post-routing area, timing and power for constant-weight designs? Building fast, calibrated cost models for design-space search.
- **Reliability of hardwired models.** Fault injection into weights and activations; accuracy degradation versus fault rate; mask ROM's immunity to soft errors; aging under a constant workload; using defect tolerance to raise effective yield.
- **Models shaped for hardwired silicon.** On a GPU a dense matrix is the cheapest layer; in hardwired silicon it is the most expensive. What do structured layers (low-rank, butterfly, sparse), lookup-based approximations and skipping inactive rows cost in accuracy, and what do they save in area? The compiler reports quality next to area for any layer type, which makes this measurable.
- **Analog backends.** Weights as conductances in resistive or one-time-programmed devices. Fixed weights remove the drift problem that holds back analog in-memory compute.

## Backlog

Ideas that are interesting but not scheduled:

- Placing weights by how often they are used: always-active weights in logic, rarely used experts in dense storage, chosen from a routing profile. The measured trade is a quarter of the area for six times the energy per use ([experiments/rom-block](experiments/rom-block/README.md)). It does not pay for Qwen4-35B, which is short of area and not of energy ([experiments/qwen4-on-a-chip](experiments/qwen4-on-a-chip/README.md#which-experts-are-used))
- Several activation bits, or whole activations, per row read: products made once per input and selected by the weight, as in Taalas's patent ([docs/related-work.md](docs/related-work.md#taalas)). Speed, for wider adders and more wires
- Several activation bits per clock instead of one (digit-serial), as a width between bit-serial and fully parallel. Shared sums of two save nothing on one-bit values and more on wider ones ([experiments/sharing-scale](experiments/sharing-scale/README.md))
- Sharing sums only within groups of about 128 neurons. Beyond that the wires cost more than the adders saved ([experiments/wide-layer-layout](experiments/wide-layer-layout/README.md))
- ROM rows that hold the sum of a few weights instead of one weight, so that fewer bits reach the adders. The adders take most of a ROM block's energy ([experiments/rom-block](experiments/rom-block/README.md#what-would-change-the-answer))
- Joining blocks of about 256 inputs into neurons of thousands: adders and registers between blocks, and the wires they need. Wider single blocks do not route (same experiment)
- Fewer glitches still. They take 30% of the energy of neurons with shared adders, down from 40%, and 25% without ([experiments/wide-layer-layout](experiments/wide-layer-layout/README.md#fewer-glitches)). What is left comes from shared bits and carries that arrive after the activations
- A lower supply voltage. Energy goes with its square, and heat holds these blocks to a fifth of the speed they could run at. By a rough estimate 0.5 V instead of 0.7 V halves the energy and costs a third of the top speed, which is more than fewer glitches can give. Measuring it takes a cell library characterized at that voltage, and ASAP7 has none at its typical corner
- Training or fine-tuning weights so that more partial sums repeat
- Summing along a wire by charge or time delay instead of with adders
- Double-sided boards, die stacking and in-chip liquid cooling for very large models
- Diffusion language models (non-autoregressive, a natural fit for fully spatial hardware)
- Hardwired draft model on the same die for speculative decoding
- Aging-aware placement
- A CIRCT-native (C++) path for performance-critical passes
