# Experiment: xDSL → CIRCT → SystemVerilog round trip

The Phase 0 deciding experiment for the IR framework (see [ADR 0001](../../docs/adr/0001-ir-framework.md)). Run on 2026-12-13.

**Question:** can we build hardware IR in Python with xDSL, hand it to CIRCT as a text file, and get correct SystemVerilog out?

**Answer:** yes, for a trivial design. Scale and memories are untested.

## The design

Two modules, built programmatically in [build.py](build.py):

- `scale5`: `y = 5·x`, written as `(x << 2) + x`. A constant weight as a shift and an adder, with no multiplier.
- `neuron`: instantiates `scale5`, adds a bias `b`, and registers the result on `clk`.

It touches all three CIRCT core dialects: `hw` (modules, instances, constants), `comb` (shift, add) and `seq` (a register).

## Run it

```sh
pip install xdsl==0.79.0
nix shell nixpkgs#circt nixpkgs#iverilog nixpkgs#yosys   # or any other source of these tools
./run.sh
```

`run.sh` exits non-zero if any step fails. Reference outputs from the original run are in [expected/](expected/).

## Results

| Step | Result |
|---|---|
| xDSL prints the design, `circt-opt` parses it | Works with xDSL's default (pretty) text format |
| CIRCT's output parsed back by xDSL, re-printed, re-parsed by CIRCT | Byte-identical: a fixed point |
| `circt-opt --lower-seq-to-sv --export-verilog` | Clean SystemVerilog ([expected/neuron.sv](expected/neuron.sv)) |
| Simulation against `(5x + b) mod 256`, all 65,536 inputs | 0 mismatches |
| Yosys reads the SystemVerilog with its built-in frontend and synthesizes it | 68 cells, 8 of them flip-flops |

Negative control: changing the shift constant from 2 to 3 in `build.py` makes step 5 fail with 64,512 mismatches, so the check can fail.

Versions: xDSL 0.79.0, CIRCT 1.164.0 (nixpkgs), Icarus Verilog 13.0, Yosys 0.71, Python 3.13.

## Findings

1. **Use the pretty format as the interchange, not the generic one.** CIRCT rejects xDSL's generic print of `hw.instance` (`requires attribute 'parameters'`). xDSL also models module types with its own `hw.modty` attribute, which only matches CIRCT in the pretty form. `run.sh` step 7 re-checks this, so we notice if it changes.
2. **Register names are lost on the way back.** CIRCT prints a register named `acc` as `%acc = seq.compreg …` and omits the `name` keyword. xDSL does not recover the name from the SSA value, so after CIRCT → xDSL the register has no `name` property. xDSL → CIRCT is unaffected, and that is the direction the compiler uses.
3. **xDSL covers only part of CIRCT.** In 0.79.0 it has `hw`, `comb`, and three `seq` ops (`compreg`, `clock_div`, `const_clock`). It has no `sv` dialect and no memory ops (`seq.firmem`, `seq.hlmem`), so it cannot read CIRCT's lowered output ([expected/lowered.mlir](expected/lowered.mlir)). The boundary is one-way in practice: xDSL writes, CIRCT lowers and emits.
4. **Yosys read CIRCT's output without a helper frontend** for this design, including `always_ff` and `var logic`. That may not hold for everything CIRCT emits.
5. **CIRCT's canonicalizer rewrites our arithmetic.** With `--canonicalize`, `x << 2` becomes the concatenation `{x[5:0], 2'h0}`. Harmless here, but passes on the CIRCT side will reshape shift-add networks, which matters once we compare structure before and after.

## Not tested

- **Scale.** Building and printing hundreds of thousands of ops from Python, and CIRCT's time and memory on the result.
- **ROMs and memories.** How a mask ROM is expressed (`hw.array_create` constants on the xDSL side, or a memory op we add ourselves) and what CIRCT emits for it.
- **Custom dialects.** Defining ouroboros's own dialects in xDSL and lowering them to `hw`/`comb`/`seq`.
- **Resets, multiple clocks, parameters.**
- **Verilator.** Simulation used Icarus Verilog.
