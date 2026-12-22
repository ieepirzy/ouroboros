# Architecture

This document describes how ouroboros is meant to be structured. It's a design, not a description of existing code. Where a decision is still open, it says so.

## The core idea

A deployed model is a fixed function: the same compute graph and the same weights on every forward pass. General-purpose accelerators pay for flexibility a fixed model never uses, and they pay above all in data movement, streaming weights from off-chip memory on every generated token.

ouroboros splits a model into what's **static** and what's **dynamic**:

| Static (fixed at compile time) | Dynamic (changes at runtime) |
|---|---|
| Weights and biases | Activations |
| Compute graph | KV cache, recurrent state |
| Tensor shapes (mostly) | Sequence length, batch, concurrent sessions |
| Op sequence | Data-dependent routing (mixture of experts, early exit) |

The static part is compiled into the hardware itself. The dynamic part gets the smallest flexible machinery that can handle it.

## Map: what runs where

The whole stack on one page. A solid green border means the step has been run end to end, so far only on the toy design in [experiments/ir-roundtrip](../experiments/ir-roundtrip/README.md). A dashed border means planned. Update this diagram whenever a box changes state.

```mermaid
flowchart TB
    subgraph PY["Python: ouroboros, built on xDSL"]
        direction TB
        FE["Frontend<br/><sub>ONNX, SafeTensors</sub>"]:::todo
        MIR["Model IR<br/><sub>graph, constant tensors, shapes</sub>"]:::todo
        OPT["Graph passes<br/><sub>quantize, fold, drop zero weights</sub>"]:::todo
        HIR["Hardware IR<br/><sub>tiles, ROM blocks, shift-add networks, schedule</sub>"]:::todo
        DSE["Design-space search<br/><sub>spatial or time-multiplexed, per layer</sub>"]:::todo
        CORE["CIRCT core dialects in xDSL<br/><sub>hw, comb, seq</sub>"]:::done
        FE --> MIR --> OPT --> HIR --> CORE
        DSE -.-> HIR
    end

    subgraph CI["CIRCT: C++ command-line tools"]
        direction TB
        LOW["circt-opt lowering<br/><sub>registers become always_ff</sub>"]:::done
        EXP["ExportVerilog"]:::done
        LOW --> EXP
    end

    subgraph BE["Backends"]
        direction TB
        SYN["Yosys synthesis"]:::done
        FPGA["nextpnr<br/><sub>FPGA: iCE40, ECP5</sub>"]:::todo
        PNR["LibreLane, OpenROAD<br/><sub>place and route</sub>"]:::todo
        GDS["GDSII and reports"]:::todo
        SYN --> FPGA
        SYN --> PNR --> GDS
    end

    subgraph VER["Verification"]
        direction TB
        GOLD["Golden model<br/><sub>Python, defines the numerics</sub>"]:::todo
        SIM["Simulation, bit-exact compare<br/><sub>Icarus now; Verilator and cocotb planned</sub>"]:::done
        EQ["Equivalence checks<br/><sub>EQY, SymbiYosys</sub>"]:::todo
        GOLD --> SIM
    end

    CORE -- ".mlir text file" --> LOW
    EXP -- ".sv file" --> SYN
    EXP -- ".sv file" --> SIM
    MIR -.-> GOLD
    SYN -.-> EQ

    classDef done stroke:#2da44e,stroke-width:3px
    classDef todo stroke-dasharray:5 4
```

Two file boundaries are worth remembering. Everything above the `.mlir` file is our Python code and is where ouroboros's own optimizations live. Everything below the `.sv` file is existing open-source EDA tooling. CIRCT sits between them and only translates.

New to the tools in this diagram? Read the [primer](primer.md).

## Pipeline

```
Frontend        ONNX · SafeTensors (+ HF config) · PyTorch export
   │
Model IR        graph · constant tensors · shapes · precision
   │            ── quantization, constant folding, fusion, sparsity
Hardware IR     tiles · ROM blocks · constant-multiplier networks · dataflow · schedule
   │            ── design-space search (area, power, timing, quality)
RTL             SystemVerilog · testbenches
   │
Backend         Yosys → OpenROAD / LibreLane → GDSII, reports
```

Every IR is serializable and inspectable. Researchers should be able to insert their own passes at any level (`CMP-13`).

## Three abstractions for extensibility

ouroboros aims to support **any architecture whose weights are fixed**, not one hardcoded model family. Generality comes from the data model, not a plugin framework. Three abstractions exist in the IR from day one, even before the early phases use all of them.

### 1. Op library

Every operation is a contract with three parts:

- **Golden model:** the exact numerical behaviour, in Python.
- **Lowering:** how it becomes hardware, either hardwired or as microcode for the programmable glue unit.
- **Cost model:** estimated area, latency and power for design-space search.

"Supports architecture X" means "X's graph uses only ops in the library." New ops plug in without touching the core.

### 2. State

Runtime state is a first-class object, because it is where architectures differ most:

- a plain MLP has none,
- a transformer has a KV cache that grows with context,
- a state-space model (Mamba-style) keeps a fixed-size recurrent state.

The compiler needs a **generator for state memories**, not a hardcoded KV cache.

### 3. Control

Data-dependent decisions about which hardware runs: the autoregressive decode loop, mixture-of-experts routing, early exit, variable sequence length. These need a small control fabric, not pure dataflow. The mixture-of-experts router itself is an ordinary fixed-weight linear layer.

## Hardwire the weights, keep the glue programmable

Nearly all fixed weights live in **linear operations**: matrix multiplications, projections, convolutions, embedding tables. That holds across MLPs, CNNs, transformers and state-space models. What makes architectures differ is mostly the **weight-free** part: norms, activations, attention scores, routing.

So the default design is hybrid:

- **Linear ops with fixed weights → hardwired.** The same problem in every architecture, and where the efficiency gains are.
- **Weight-free glue → a small programmable vector unit.** A small share of the compute. A new activation function is new microcode, not new silicon.

Hardwiring specific glue ops is still possible later as an optimization.

## Mapping: a dial, not a choice

Each layer sits somewhere on a spectrum:

| | Fully spatial | ROM + shared compute |
|---|---|---|
| Weights live as | Dedicated shift-add networks | Mask ROM bits next to multipliers |
| Cost per weight | ~100+ transistors (logic + accumulation) | A few transistors of storage, plus a shared multiplier |
| Speed | Highest | Lower, time-multiplexed |
| Good for | Small layers, small models | Large layers |

Neither involves fetching weights over a bus. In both, a weight is a local, single-cycle resource.

At scale ROM wins on density, and logic on energy: at 7 nm, ternary weights in 64-row ROM take a quarter of the area and six times the energy of the same weights in logic ([experiments/rom-block](../experiments/rom-block/README.md)). For tiny models, fully spatial is simplest and fastest. The compiler chooses **per layer**, and where the crossover falls (as a function of model size, process node and concurrency) is an open research question this project means to measure.

### Utilization and autoregression

A fully spatial pipeline has a utilization problem in autoregressive decode: token *n+1* can't enter layer 1 until token *n* has left the last layer. Layer depth is an unbreakable dependency, while the autoregressive dependency comes from sampling. Causal attention isn't the obstacle: in a wavefront pipeline, the keys and values a token needs at layer *k* are already computed when it gets there.

Ways to fill the pipeline:

- **Prefill:** prompt tokens are known, so they go down the pipeline as a wavefront.
- **Concurrent sessions:** independent streams occupy different layers.
- **Speculative decoding:** a draft model (or multi-token prediction heads) proposes tokens that are verified in parallel. Wrong guesses cost energy, not latency.

## Backends

Backends are pluggable (`CMP-09`). Planned:

- **Simulation:** Verilator, with cocotb testbenches.
- **FPGA:** Yosys + nextpnr (Lattice ECP5 / iCE40).
- **ASIC, open PDKs:** sky130, GF180MCU and IHP SG13G2 through LibreLane / OpenROAD.
- **Later / research:** commercial PDKs (under NDA, out of tree), and analog backends where weights are conductances in resistive or one-time-programmed devices.

## IR framework

**Status: decided.** xDSL dialects with a CIRCT backend, accepted 2026-12-14. See [ADR 0001](adr/0001-ir-framework.md).

| Option | Pros | Cons |
|---|---|---|
| Standalone Python IR, direct SystemVerilog emission | Fastest to start, no dependencies | Not interoperable; reinvents what CIRCT already does |
| **xDSL dialects + CIRCT command-line backend** (chosen) | Python iteration speed; MLIR-compatible textual IR; CIRCT's `hw`/`comb`/`seq` dialects and ExportVerilog for free; ports to native MLIR later | Depends on two fast-moving projects staying compatible; xDSL covers only part of CIRCT |
| Native MLIR / CIRCT in C++ | Most powerful, best performance, largest ecosystem | Heavy build, unstable APIs, steep learning curve, slow edit-compile loop |

The deciding experiment (round-trip a trivial `hw` module from xDSL through `circt-opt` to SystemVerilog) passed on 2026-12-13: see [experiments/ir-roundtrip](../experiments/ir-roundtrip/README.md). The two follow-up probes passed on 2026-12-14: [scale](../experiments/ir-scale/README.md) and [a ROM as a black box](../experiments/ir-rom/README.md).
