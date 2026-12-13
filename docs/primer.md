# Primer: IRs, MLIR, CIRCT, xDSL and SystemVerilog

Background for anyone who knows software but not hardware compilers. The running example is the toy design from [experiments/ir-roundtrip](../experiments/ir-roundtrip/README.md).

## The compiler side

**An IR (intermediate representation) is a compiler's working data structure.** A parser gives you a syntax tree. An IR is what the tree becomes once you want to transform it: a list of operations, each producing a named value that later operations consume.

**MLIR is a kit for defining IRs.** Instead of one fixed instruction set, you define *dialects*: named sets of operations and types. All dialects share one text format, one parser and one pass infrastructure, so they can be mixed in a file and lowered into each other step by step.

**CIRCT is LLVM for hardware.** It is a collection of MLIR dialects for circuits, with passes and a SystemVerilog emitter, written in C++. The dialects that matter here:

| Dialect | What it describes | Examples |
|---|---|---|
| `hw` | Structure | modules, ports, instances, constants |
| `comb` | Combinational logic: pure functions of the inputs | `comb.add`, `comb.shl`, `comb.mux` |
| `seq` | State | `seq.compreg` (a register), clocks |
| `sv` | SystemVerilog-shaped constructs, used just before emission | `sv.alwaysff`, `sv.wire` |

**xDSL is MLIR reimplemented in Python.** It reads and writes the same text format, so IR built in xDSL can be handed to the C++ tools as a file. For ouroboros this means the compiler passes live in Python, next to the golden model, and CIRCT does the work of producing legal SystemVerilog.

The toy neuron, as IR:

```mlir
hw.module @neuron(in %clk: !seq.clock, in %x: i8, in %b: i8, out y: i8) {
  %0 = hw.instance "w0" @scale5(x: %x: i8) -> (y: i8)
  %1 = comb.add %0, %b : i8
  %2 = seq.compreg name "acc" %1, %clk : i8
  hw.output %2 : i8
}
```

## SystemVerilog

**SystemVerilog describes a circuit, not a program.** Nothing executes top to bottom. Every statement describes hardware that exists all at once.

The same neuron, as CIRCT emitted it:

```systemverilog
module neuron(
  input        clk,
  input  [7:0] x, b,
  output [7:0] y
);
  wire [7:0] _w0_y;
  scale5 w0 (.x(x), .y(_w0_y));

  var logic [7:0] acc;
  always_ff @(posedge clk)
    acc <= _w0_y + b;

  assign y = acc;
endmodule
```

- **`module`** is a component with pins. `[7:0]` is a bundle of eight wires, bit 7 down to bit 0.
- **An instantiation** (`scale5 w0 (...)`) places a physical copy of another module and connects its pins. It is not a function call: two instances are two copies of the hardware.
- **`assign`** is a relation that always holds. `assign y = (x << 2) + x` is an adder permanently wired between `x` and `y`. When `x` changes, `y` follows after the gates settle. This is **combinational** logic, and it has no memory.
- **`always_ff @(posedge clk)`** describes flip-flops. At each rising edge of `clk`, the register samples its input and holds that value until the next edge. This is **sequential** logic, and it is the only place state exists.
- **`<=`** (non-blocking assignment) means every register reads its input at the edge, and then all of them update together. That is why statement order does not matter.

### The mental model

A synchronous circuit is a discrete-time dynamical system:

- the registers are the state,
- the combinational logic is the update function,
- the clock is the time step.

*Timing closure* means the update function settles within one time step. The slowest path through combinational logic between two registers sets the maximum clock frequency.

A consequence worth internalizing: delay measured in clock cycles comes only from registers. Chain two `neuron`s and a change at the first `x` reaches the final `y` after two rising edges, one per register. No amount of `assign` can add a cycle of delay, because combinational logic has nothing to hold a value with. It can only make the settling time longer.

### How IR maps to SystemVerilog

| IR | SystemVerilog |
|---|---|
| `hw.module` | `module … endmodule` |
| `hw.instance` | an instantiation |
| `comb.*` | expressions in `assign` |
| `seq.compreg` | an `always_ff` block and a `logic` variable |

## Why this matters for ouroboros

`scale5` is the project in miniature. A multiply by the known weight 5 became one shift and one adder, and the shift costs nothing, because it is only wiring. A general multiplier that could handle any weight would be many times larger. The compiler does this for every weight in a model.
