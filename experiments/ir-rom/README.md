# Experiment: a ROM as a black box

One of the two probes left open by [ADR 0001](../../docs/adr/0001-ir-framework.md). Run on 2026-12-14.

**Question:** xDSL has no CIRCT memory operations. Can a design that uses a ROM still go through the xDSL → `circt-opt` path?

**Answer:** yes. The ROM is declared as a module with no body, instantiated like any other, and its contents travel in a side file.

## What was built

[build.py](build.py) builds, in xDSL, a 64-term dot product that takes one term per clock:

```
acc   <= acc + rom[count] * x
count <= count + 1
```

- The ROM is `hw.module.extern @rom64x8(addr: i6) -> (data: i8)`, with a `hw.instance` of it.
- `count` and `acc` are `seq.compreg` registers with a synchronous reset, each feeding back into itself.
- The contents are in `weights.hex`, outside the IR.

Downstream, the module `rom64x8` is supplied by [rom64x8.sv](rom64x8.sv) for simulation and by the port-only [rom64x8_blackbox.v](rom64x8_blackbox.v) for synthesis. In a real flow a hard macro's views take those places.

```sh
pip install xdsl==0.79.0 numpy
nix shell nixpkgs#circt nixpkgs#iverilog nixpkgs#yosys
./run.sh
```

## Results

| Step | Result |
|---|---|
| xDSL builds and verifies the design, `circt-opt` parses it | Works |
| Registers lowered, SystemVerilog exported | Works; the output instantiates `rom64x8` and contains no body for it |
| Simulation of 100 random dot products against numpy | 0 mismatches |
| Same test with different ROM contents (negative control) | 100 mismatches |
| Yosys synthesis with the ROM kept as a black box | 517 cells plus 1 `rom64x8` |

xDSL 0.79.0, CIRCT 1.164.0, Icarus Verilog 13.0, Yosys 0.71.

## Findings

1. **Extern modules and instances cross the boundary in xDSL's pretty format.** This is also what lets a large design be split across files.
2. **Registers with feedback and reset work.** In xDSL a register that feeds itself is built on a placeholder input and connected afterwards; `hw.module` bodies may use a value before its definition.
3. **xDSL's `hw.module.extern` accepts parameters, but its `hw.instance` cannot pass them**, which is the gap found in the round-trip experiment. So a macro of each shape is a separately named module, not one parameterized module.
4. **The weight contents never enter the IR.** They are a compiler output alongside it. The compiler has to keep the two consistent, for example with a digest of the contents in the module name or a manifest.

## Not tested

- A real hard macro with timing and layout views.
- A ROM read that takes a clock cycle. This one is combinational.
- Many ROM instances, or contents large enough to matter.
