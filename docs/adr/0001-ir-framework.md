# ADR 0001: IR framework

- **Status:** Proposed. The deciding experiment and both follow-up probes have passed (2026-12-14). Awaiting acceptance.
- **Date:** 2026-12-13
- **Roadmap item:** Phase 0, "IR framework decision"

## Context

ouroboros needs an intermediate representation for hardware and a way to turn it into SystemVerilog. [architecture.md](../architecture.md#ir-framework) lists three options: a standalone Python IR with our own emitter, xDSL dialects with CIRCT as a command-line backend, or native MLIR/CIRCT in C++.

The compiler is written in Python, next to the golden model, and mostly by agents. Writing our own SystemVerilog emitter would mean re-solving problems CIRCT has already solved.

## Proposed decision

Build ouroboros's IRs as **xDSL dialects**, lower them in Python to CIRCT's `hw`, `comb` and `seq` dialects, write that out as MLIR text, and let **`circt-opt`** lower and export SystemVerilog.

Rules that follow from the experiments:

1. The interchange is xDSL's **pretty** text format. The generic format is not accepted by CIRCT.
2. The boundary is **one-way**. Nothing in the compiler depends on reading CIRCT's output back into xDSL.
3. Every optimization ouroboros is responsible for (constant-coefficient arithmetic, zero elimination, mapping choices) happens **on the xDSL side**, where we can test it. CIRCT passes are limited to lowering and export unless a pass is covered by an equivalence check.
4. xDSL and CIRCT versions are **pinned together**, and the round-trip experiment runs in CI as a canary for format drift.
5. Designs up to about a million weights may be emitted as **one flat module**. Larger designs are emitted as many modules, written out as they are built, and handed to CIRCT as separate files joined by `hw.module.extern` declarations.
6. Hard macros such as ROMs are **extern modules**, one named module per shape, with their contents in side files that the compiler keeps consistent with the IR.

## Evidence

[experiments/ir-roundtrip](../../experiments/ir-roundtrip/README.md): a two-module design with a constant multiply, an instance and a register went xDSL → `circt-opt` → SystemVerilog, simulated bit-exact over all 65,536 inputs, and synthesized in Yosys. xDSL 0.79.0, CIRCT 1.164.0.

## Probes

Both were open when this ADR was first written. Both passed on 2026-12-14.

- **Scale** ([experiments/ir-scale](../../experiments/ir-scale/README.md)). The digit classifier (1,184 weights) goes end to end in under a second and a 100k-weight MLP in about seven, both bit-exact in simulation. A million weights in one flat module takes 51 s and 1.6 GB to emit and 17 s and 0.9 GB in `circt-opt`. Cost is linear in weights. Python-side construction is the slower half, at about 49 µs and 1.5 kB per weight, which rules out a single flat module for designs of hundreds of millions of weights and leads to rule 5.
- **ROM** ([experiments/ir-rom](../../experiments/ir-rom/README.md)). A ROM declared as `hw.module.extern` and instantiated from xDSL, with registers and reset around it, goes through `circt-opt` to SystemVerilog, simulates bit-exact with a behavioural ROM model, and synthesizes with the ROM kept as a black box. xDSL's missing memory operations are therefore not a blocker, which leads to rule 6.

Still undemonstrated: emitting a design of hundreds of millions of weights as separate files (rule 5 at full size), and a real hard macro with timing and layout views.

## Consequences

- We depend on two fast-moving projects and on their text formats staying compatible. The CI canary is the mitigation.
- xDSL's CIRCT coverage is partial. We will likely need to add ops to xDSL (upstream where possible) for memories and anything else we emit.
- A later move to native MLIR in C++ for hot passes stays possible, because the IR is already MLIR-compatible text.

## Fallback

If either probe fails badly: a standalone Python IR with direct SystemVerilog emission for Phase I, revisiting CIRCT later.
