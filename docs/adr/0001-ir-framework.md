# ADR 0001: IR framework

- **Status:** Proposed. The deciding experiment passed; two probes remain before this is accepted.
- **Date:** 2026-12-13
- **Roadmap item:** Phase 0, "IR framework decision"

## Context

ouroboros needs an intermediate representation for hardware and a way to turn it into SystemVerilog. [architecture.md](../architecture.md#ir-framework) lists three options: a standalone Python IR with our own emitter, xDSL dialects with CIRCT as a command-line backend, or native MLIR/CIRCT in C++.

The compiler is written in Python, next to the golden model, and mostly by agents. Writing our own SystemVerilog emitter would mean re-solving problems CIRCT has already solved.

## Proposed decision

Build ouroboros's IRs as **xDSL dialects**, lower them in Python to CIRCT's `hw`, `comb` and `seq` dialects, write that out as MLIR text, and let **`circt-opt`** lower and export SystemVerilog.

Rules that follow from the experiment:

1. The interchange is xDSL's **pretty** text format. The generic format is not accepted by CIRCT.
2. The boundary is **one-way**. Nothing in the compiler depends on reading CIRCT's output back into xDSL.
3. Every optimization ouroboros is responsible for (constant-coefficient arithmetic, zero elimination, mapping choices) happens **on the xDSL side**, where we can test it. CIRCT passes are limited to lowering and export unless a pass is covered by an equivalence check.
4. xDSL and CIRCT versions are **pinned together**, and the round-trip experiment runs in CI as a canary for format drift.

## Evidence

[experiments/ir-roundtrip](../../experiments/ir-roundtrip/README.md): a two-module design with a constant multiply, an instance and a register went xDSL → `circt-opt` → SystemVerilog, simulated bit-exact over all 65,536 inputs, and synthesized in Yosys. xDSL 0.79.0, CIRCT 1.164.0.

## Open before accepting

- **Scale probe.** Emit a design the size of the Phase I target (a ~100k-parameter MLP, fully spatial) from xDSL and measure build time, text size, and `circt-opt` time and memory. If Python-side construction is the bottleneck, that changes the plan.
- **ROM probe.** Express a weight ROM and get a sensible SystemVerilog memory or case table out. xDSL has no CIRCT memory ops today, so this may need us to add them.

## Consequences

- We depend on two fast-moving projects and on their text formats staying compatible. The CI canary is the mitigation.
- xDSL's CIRCT coverage is partial. We will likely need to add ops to xDSL (upstream where possible) for memories and anything else we emit.
- A later move to native MLIR in C++ for hot passes stays possible, because the IR is already MLIR-compatible text.

## Fallback

If either probe fails badly: a standalone Python IR with direct SystemVerilog emission for Phase I, revisiting CIRCT later.
