<p align="center">
  <img src="docs/assets/banner.svg" alt="ouroboros: fixed weights in, silicon out" width="100%">
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-e8a45c"></a>
  <img alt="Status: experimental compiler" src="https://img.shields.io/badge/status-experimental%20compiler-24796b">
  <a href="ROADMAP.md"><img alt="Roadmap" src="https://img.shields.io/badge/roadmap-phase%20I-3a4b5c"></a>
</p>

**ouroboros** is an open-source compiler that turns a quantized neural network into synthesizable SystemVerilog. The weights become part of the circuit. Change the weights and you generate a different circuit.

## What works today

The compiler takes a fixed-weight multilayer perceptron (MLP) in the project's JSON format and generates a fully parallel circuit through xDSL and CIRCT. The included 4-bit and 8-bit digit classifiers each have **1,184 weights** across two layers (64 → 16 → 10).

The [test suite](tests/) simulates the generated RTL with Icarus Verilog and compares its outputs bit for bit with the [Python reference model](docs/numerics.md). Each classifier is checked on 1,042 inputs, including all 540 held-out images.

[Phase I](ROADMAP.md) continues with physical design. Simulation establishes agreement on the tested inputs. Area, latency and energy gains still need to be measured against a conventional baseline.

## Why hardwire a model?

A programmable accelerator can load a new set of weights for each model. When the same model runs repeatedly, what could we save by building those weights into the hardware?

**Taalas has demonstrated the feasibility of model-specific inference in silicon.** For Llama 3.1 8B on its HC1 chip, [Taalas reported](https://taalas.com/the-path-to-ubiquitous-ai/) **17,000 tokens per second per user**, nearly 10× the fastest comparison in its launch benchmark. Taalas also reported some quality loss from using a mix of 3-bit and 6-bit weights. Those figures describe HC1. Ouroboros explores a different implementation and has no silicon speed measurements yet.

Our goal is to make the tradeoffs reproducible with open tools. For ultra-low-latency sensing, the first question is how quickly a circuit can turn a sample into a decision. At the other extreme, [scaling toward a trillion parameters](docs/related-work.md) raises questions about how much logic, storage and wiring can fit on a chip.

## How it works

The compiler knows every coefficient before it emits hardware. For example, a neuron that needs `7 × x` can compute `(x << 3) - x` with sufficient intermediate precision. A zero weight contributes no logic. Neurons in the same layer can reuse shifted copies of an input.

```mermaid
flowchart TD
    A["Quantized MLP in JSON"] --> B["Lower fixed weights to shifts, adds and subtracts"]
    B --> C["CIRCT emits SystemVerilog"]
    C --> D["Icarus Verilog simulation"]
    A --> E["Python reference model"]
    D --> F["Compare output bits"]
    E --> F
```

The [architecture](docs/architecture.md) describes future options for larger models, including storing weights near arithmetic units and sharing those units across multiple operations.

## Scope

**In scope:** any model whose weights are fixed after training and whose operations are in the op library. New ops plug in. Phase I targets MLPs, Phase II small transformers, and Phase III mixture-of-experts and multi-die designs.

**Out of scope:** online learning, weights that change during operation, and neuromorphic hardware. Also out of scope: building a general programmable accelerator. If the weights aren't constants, this is the wrong tool.

**Reality check:** open process kits (sky130, GF180, IHP SG13G2) are many times less dense than the leading-edge nodes commercial chips use. The near-term targets are small models, simulation, FPGAs and small shuttle runs. The compiler is the product. The process node is a backend setting.

## Try it

```sh
pip install -e ".[dev]"
nix develop                      # circt-opt, iverilog, yosys at pinned versions
python -m ouroboros compile models/digits_w4a4.json --out build
python -m ouroboros cost models/digits_w4a4.json --out build
pytest -q                        # includes bit-exact simulation of the generated hardware
```

`compile` turns the quantized digit classifier into SystemVerilog with every weight as wiring and adders, and no multipliers, as one module per neuron. `cost` also synthesizes it and prints gates, transistors and logic depth for each layer. The tests simulate that hardware and compare it with the golden model on every held-out image.

## Documentation

| Document | Contents |
|---|---|
| [docs/architecture.md](docs/architecture.md) | A one-page map of the stack, IR layers, the op / state / control abstractions, mapping strategy, backends |
| [docs/numerics.md](docs/numerics.md) | What the hardware computes, bit for bit: formats, rounding, saturation, accumulator widths |
| [docs/measurements.md](docs/measurements.md) | Figures the compiler has produced so far, and how to reproduce them |
| [docs/primer.md](docs/primer.md) | Background: what IRs, MLIR, CIRCT, xDSL and SystemVerilog are |
| [docs/adr/](docs/adr/) | Decision records |
| [docs/related-work.md](docs/related-work.md) | Taalas, Ankhdjet and others: what they did, what to reuse, and the arithmetic for 500–1000B models |
| [docs/requirements.md](docs/requirements.md) | Numbered requirements (`CMP`, `OPT`, `NUM`, `VER`, …) and the phase each one belongs to |
| [docs/verification.md](docs/verification.md) | Golden model, bit-exact checking, equivalence, fault injection, measurement |
| [docs/toolchain.md](docs/toolchain.md) | The free and open-source EDA tools ouroboros builds on |
| [ROADMAP.md](ROADMAP.md) | Phases, milestones and research tracks |

## Contributing

Contributions are welcome, especially from people with backgrounds in compilers, digital design, EDA, numerics or device physics. Read [CONTRIBUTING.md](CONTRIBUTING.md) first. The short version: **verification decides whether a change is done.** A pass that isn't checked against the golden model isn't finished.

Good first areas include new ops for the library, verification tooling and cost models calibrated against real place-and-route runs.

## License

[Apache License 2.0](LICENSE). The RTL, layouts and other artifacts **produced by** the compiler belong to whoever ran it. The license covers ouroboros itself, not your outputs.
