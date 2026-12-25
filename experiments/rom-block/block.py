"""Lay out a ternary layer whose weights sit in mask ROM: arrays as macros, adders and running totals as cells.

Every clock reads one row of every array for one bit of the activations, or for several with --take. Each neuron adds
what its bit lines say and keeps a running total. Checks the hardware against the golden model, maps it with Yosys and
places and routes it with OpenROAD. Prints one line of JSON. See README.md.
"""

import argparse
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from xdsl.dialects import hw
from xdsl.dialects.builtin import ModuleOp, StringAttr
from xdsl.ir import Region, SSAValue

HERE = Path(__file__).resolve().parent
LOGIC = HERE.parent / "wide-layer-layout"
sys.path.insert(0, str(LOGIC))

from read import WAIT  # noqa: E402
from run import synthesize, weights  # noqa: E402

from ouroboros.backend import export_systemverilog  # noqa: E402
from ouroboros.golden import Layer, QuantizedMLP  # noqa: E402
from ouroboros.lower import lower_parallel  # noqa: E402
from ouroboros.lower.layer import Builder, full_adder_module, module_ports  # noqa: E402
from ouroboros.lower.tree import CELL_SUM, Columns  # noqa: E402

BITS = 8
TOGETHER = 8  # neurons that share control registers
HOLD_FOR = 16  # neurons that share the registers with whole activations
IN_TIME = 28  # when a tree should be done, in the units of tree.py, about 22 ps
PAUSE = 20  # clocks between products in the check of the clock switch
NEAR = 4  # arrays whose bit lines are merged first: two rows of two that face each other
EDGES = {"cell_rise": "rise", "rise_transition": "rise_slew", "cell_fall": "fall", "fall_transition": "fall_slew"}
CPP, STEP = 0.054, 0.27  # um: gate pitch, height of a row of library cells
CELL_ROW, GROUND, GROUND_EVERY, WORD = 0.081, 0.027, 8, 0.081
# Widths of the library cells that drive the array, um.
WIDTH = {
    "INVx1": 0.162,
    "INVx4": 0.324,
    "NAND2xp5": 0.216,
    "AND3x1": 0.324,
    "AND2x2": 0.324,
    "OR2x2": 0.324,
    "BUFx2": 0.27,
    "BUFx8": 0.648,
    "HB1xp67": 0.216,
}
# Precharge, keeper, latch and output of one bit line: nine gates side by side and a break. Counted, not drawn.
SENSE = 10 * CPP
FILL, EDGE, TAP = 0.9, 0.108, 0.174


def macro_size(rows: int, neurons: int) -> dict[str, float]:
    """A drawn array, and strips of library cells beside it that are only counted."""
    array_w, array_h = WORD * rows, CELL_ROW * neurons + GROUND * math.ceil(neurons / GROUND_EVERY)
    sense_w = math.ceil(2 * neurons * SENSE / FILL / math.floor(array_h / STEP) / CPP) * CPP
    width = math.ceil((array_w + sense_w + 2 * EDGE + TAP) / CPP) * CPP
    cells = {
        **{"INVx1": 1, "INVx4": rows + 1, "NAND2xp5": rows, "AND3x1": rows / 8, "BUFx2": 8},
        **{"AND2x2": 2, "OR2x2": 1, "BUFx8": 2, "HB1xp67": 2 + WAIT[rows]},
    }
    cells = sum(n * WIDTH[cell] for cell, n in cells.items())
    strip_h = math.ceil(cells / FILL / width) * STEP
    height = math.ceil((array_h + 2 * EDGE + strip_h) / STEP) * STEP
    return {"width": width, "height": height, "strip": strip_h, "array_um2": array_w * array_h, "um2": width * height}


def pins(rows: int, neurons: int) -> tuple[list[str], list[str]]:
    return (
        ["ck", "x", *(f"g{i}" for i in range(rows // 8)), *(f"l{i}" for i in range(8))],
        [f"{s}{i}" for i in range(neurons) for s in "pn"],
    )


def write_views(out: Path, name: str, rows: int, neurons: int, t: dict) -> None:
    """LEF and liberty of one array, and an empty module for synthesis."""
    size = macro_size(rows, neurons)
    w, h = size["width"], size["height"]
    inputs, outputs = pins(rows, neurons)

    def track(y: float) -> float:
        return 0.012 + 0.048 * round((y - 0.012) / 0.048)

    lef = [
        "VERSION 5.8 ;",
        'BUSBITCHARS "[]" ;',
        'DIVIDERCHAR "/" ;',
        f"MACRO {name}",
        "  CLASS BLOCK ;",
        "  ORIGIN 0 0 ;",
        f"  FOREIGN {name} 0 0 ;",
        f"  SIZE {w:.3f} BY {h:.3f} ;",
        "  SYMMETRY X Y ;",
    ]

    def pin(n: str, direction: str, use: str, rects: list[tuple[float, float, float, float]]) -> None:
        lef.extend([f"  PIN {n}", f"    DIRECTION {direction} ;", f"    USE {use} ;", "    PORT", "      LAYER M4 ;"])
        lef.extend(f"        RECT {a:.3f} {b:.3f} {c:.3f} {d:.3f} ;" for a, b, c, d in rects)
        lef.extend(["    END", f"  END {n}"])

    for i, n in enumerate(inputs):
        y = (
            track(0.15 + i * (size["strip"] - 0.2) / len(inputs))
            if len(inputs) * 0.048 < size["strip"] - 0.2
            else track(0.1 + i * 0.048)
        )
        pin(n, "INPUT", "CLOCK" if n == "ck" else "SIGNAL", [(0.0, y - 0.012, 0.2, y + 0.012)])
    base = size["strip"] + EDGE
    pitch = (h - base - EDGE) / neurons
    for i, n in enumerate(outputs):
        y, column = track(base + (i // 2 + 0.3) * pitch) + 0.048 * (i % 2), i % 2
        x = w - 0.45 + 0.23 * column
        pin(n, "OUTPUT", "SIGNAL", [(x, y - 0.012, x + 0.2, y + 0.012)])
    stripes = [(0.3, 0.25 + 0.7 * k, w - 0.55, 0.25 + 0.7 * k + 0.12) for k in range(int((h - 0.5) / 0.7) + 1)]
    pin("VDD", "INOUT", "POWER", stripes[::2])
    pin("VSS", "INOUT", "GROUND", stripes[1::2])
    lef += [
        "  OBS",
        *(line for m in ("M1", "M2", "M3") for line in (f"    LAYER {m} ;", f"      RECT 0 0 {w:.3f} {h:.3f} ;")),
        "  END",
        f"END {name}",
        "END LIBRARY",
    ]
    (out / f"{name}.lef").write_text("\n".join(lef) + "\n")

    loads = ", ".join(f"{x:g}" for x in t["loads_ff"])
    tables = [
        f'        {kind} (by_load) {{ index_1 ("{loads}"); values ("{", ".join(f"{v:.2f}" for v in t[key])}"); }}'
        for kind, key in EDGES.items()
    ]
    lib = [
        f"library ({name}) {{",
        "  delay_model : table_lookup;",
        '  time_unit : "1ps"; voltage_unit : "1V"; current_unit : "1mA";',
        '  pulling_resistance_unit : "1kohm"; leakage_power_unit : "1pW"; capacitive_load_unit (1, ff);',
        "  nom_process : 1; nom_temperature : 25; nom_voltage : 0.7;",
        *(f"  {side}_threshold_pct_{edge} : 50;" for side in ("input", "output") for edge in ("rise", "fall")),
        *(
            f"  slew_lower_threshold_pct_{edge} : 10; slew_upper_threshold_pct_{edge} : 90;"
            for edge in ("rise", "fall")
        ),
        "  default_max_transition : 320;",
        "  voltage_map (VDD, 0.7); voltage_map (VSS, 0.0);",
        f'  lu_table_template (by_load) {{ variable_1 : total_output_net_capacitance; index_1 ("{loads}"); }}',
        f"  cell ({name}) {{",
        f"    area : {size['um2']:.3f}; is_macro_cell : true; interface_timing : true;",
        '    pg_pin (VDD) { pg_type : primary_power; voltage_name : "VDD"; }',
        '    pg_pin (VSS) { pg_type : primary_ground; voltage_name : "VSS"; }',
        # Without this the power tool does not see that the outputs switch, nor anything behind them.
        '    ff (Q, QN) { clocked_on : "ck"; next_state : "x"; }',
        f"    pin (ck) {{ direction : input; clock : true; capacitance : {t['ck_ff']}; }}",
    ]
    for n in inputs[1:]:
        cap = t["x_ff"] if n == "x" else t["select_ff"]
        lib.append(f"    pin ({n}) {{ direction : input; capacitance : {cap};")
        for kind, value in (("setup_rising", t["setup"]), ("hold_falling", t["hold"])):
            limits = " ".join(f'{edge}_constraint (scalar) {{ values ("{value}"); }}' for edge in ("rise", "fall"))
            lib.append(f'      timing () {{ related_pin : "ck"; timing_type : {kind}; {limits} }}')
        lib.append("    }")
    for n in outputs:
        lib += [
            f'    pin ({n}) {{ direction : output; function : "Q"; max_capacitance : {t["loads_ff"][-1]};',
            "      related_power_pin : VDD; related_ground_pin : VSS;",
            '      timing () { related_pin : "ck"; timing_type : rising_edge;',
            *tables,
            "    } }",
        ]
    lib += ["  }", "}"]
    (out / f"{name}.lib").write_text("\n".join(lib) + "\n")
    ports = [*(f"input {n}" for n in inputs), *(f"output {n}" for n in outputs)]
    (out / f"{name}_empty.v").write_text(f"(* blackbox *) module {name} ({', '.join(ports)}); endmodule\n")


def write_model(out: Path, name: str, rows: int, neurons: int, w: np.ndarray, t: dict) -> None:
    """A simulation model of the arrays. Which one an instance is, it learns from its own name."""
    inputs, outputs = pins(rows, neurons)
    groups = rows // 8
    ports = [*(f"input {n}" for n in inputs), *(f"output {n}" for n in outputs)]
    (out / f"{name}.v").write_text(f"""`timescale 1ps/1ps
module {name} ({", ".join(ports)});
  parameter RISE = {t["model_rise"]}, FALL = {t["model_fall"]};
  reg [{2 * neurons - 1}:0] cells [0:{rows - 1}], q, read;
  reg [15:0] late [0:{2 * neurons - 1}];
  wire [{groups - 1}:0] g = {{{", ".join(f"g{i}" for i in reversed(range(groups)))}}};
  wire [7:0] l = {{{", ".join(f"l{i}" for i in reversed(range(8)))}}};
  integer r, i;
  reg [8 * 512 - 1:0] file;
  initial begin
    $sformat(file, "{out}/%m.hex");
    $readmemh(file, cells);
    $sformat(file, "{out}/%m.late");
    $readmemh(file, late);
  end
  // A one shows when its bit line has fallen, sooner or later by the number of drains on it. A zero shows when the
  // latches open. Until then the outputs hold what was read before.
  always @(posedge ck) begin
    read = 0;
    if (x) for (r = 0; r < {rows}; r = r + 1) if (g[r / 8] && l[r % 8]) read = cells[r];
    for (i = 0; i < {2 * neurons}; i = i + 1) q[i] <= #(`ROM_DELAY * (read[i] ? RISE + late[i] : FALL)) read[i];
  end
  assign {{{", ".join(reversed(outputs))}}} = q;
endmodule
""")
    for c in range(w.shape[1] // rows):
        part = w[:, c * rows : (c + 1) * rows]
        on = np.stack([part > 0, part < 0], axis=1).reshape(2 * neurons, rows)  # p0, n0, p1, n1, ...
        words = [sum(1 << int(i) for i in np.flatnonzero(on[:, r])) for r in range(rows)]
        # From the mean number of drains to the largest, as in read.py.
        mean, most = 0.3 * rows, min(rows, 0.3 * rows + 4 * (0.21 * rows) ** 0.5)
        late = np.clip((on.sum(axis=1) - mean) / (most - mean), -1, 1) * t["model_spread"]
        for path in (f"tb.dut.rom{c}",):
            (out / f"{path}.hex").write_text("".join(f"{v:x}\n" for v in words))
            (out / f"{path}.late").write_text("".join(f"{max(0, round(t['model_spread'] + v)):x}\n" for v in late))


def expert(w: np.ndarray, rows: int, share: int, which: int) -> np.ndarray:
    """The weights of one matrix. Arrays that hold the same inputs of different matrices are neighbours."""
    return w.reshape(len(w), -1, share, rows)[:, :, which].reshape(len(w), -1)


def widths(rows: int, columns: int, take: int = 1) -> tuple[int, int]:
    """Bits of a neuron's total, and of the sum of one read, or of each of the two numbers it is left in."""
    if take == 1:  # The total is halved after each bit, so it stays below twice one bit's sum.
        return 1 + math.ceil(math.log2(2 * rows * columns + 1)), 1 + math.ceil(math.log2(columns + 1))
    most = (1 << take) - 1
    # After each pass over the rows the total is shifted down by the bits it took, so it stays below 1 + 1 / most times
    # one pass. With all bits in one pass there is nothing to shift.
    total = rows * columns * (most if take == BITS else most + 1)
    return 1 + math.ceil(math.log2(total + 1)), math.ceil(math.log2(columns * (2 * most + 1) + 1))


class TwoRows(Columns):
    """An adder tree that stops when two numbers are left.

    A column's last carry comes late. If the next column has to add it, to get from three bits to two, a chain grows
    through all columns. So where that would take too long, only the other two bits are added.
    """

    def words(self) -> list[SSAValue]:
        rows: list[list[SSAValue]] = [[], []]
        for c, column in enumerate(self.columns):
            while (waiting := len(column[0]) + len(column[1])) > 2:
                if waiting == 3 and max(ready for ready, _, _ in column[0] + column[1]) + CELL_SUM > IN_TIME:
                    self._add_last_two(c, one=False)  # the two that are ready first
                else:
                    self._add_with_cell(c)
            left = [self._pop(column)[1] for _ in range(len(column[0]) + len(column[1]))]
            for row in rows:
                row.append(left.pop() if left else self.b.const(0, 1))
        return [self.b.pack(row, 1) for row in rows]


def signed_sum(columns: int, take: int) -> ModuleOp:
    """The adder tree for reads of several activation bits. Its input has a word u per column, and above them a bit n.

    u is x for weight 1, ~x for -1 and 0 for 0, and n says that the weight is -1. Since -x = ~x + 1 - 2**take, the sum
    is that of u + n + (1 - n) * 2**take over the columns, less 2**take for each. The caller takes those off. What is
    left is not negative, and comes out as two numbers that are not added yet.
    """
    width = widths(1, columns, take)[1]
    module_type, block = module_ports([("a", columns * (take + 1))], ("q", 2 * width))
    b = Builder()
    tree = TwoRows(b, width, cell=lambda *wires: b.full_adder_cell("mlp_fa", *wires))
    for c in range(columns):
        for bit in range(take):
            tree.add_bit(b.extract(block.args[0], c * take + bit, 1), bit, ready=2)  # behind the gates that make u
        negative = b.extract(block.args[0], columns * take + c, 1)
        tree.add_bit(negative, 0)
        tree.add_bit(negative, take, inverted=True)
    total = b.concat(tree.words(), 2 * width)
    block.add_ops([*b.ops, hw.OutputOp([total])])
    module = ModuleOp([full_adder_module("mlp_fa"), hw.HWModuleOp(StringAttr("tree"), module_type, Region(block))])
    module.verify()
    return module


def top(
    name: str, rows: int, neurons: int, columns: int, share: int = 1, take: int = 1, switch: bool = False
) -> tuple[str, int, int]:
    """The block around the arrays, in SystemVerilog. Returns it with the widths of a total and of one row's sum.

    A read is for `take` bits of the activations. With one, that bit decides whether the array reads at all. With more,
    the array gives the weights as they are, and the activations meet them in front of the adders.

    With `share`, that many matrices take turns on the adders. Port x then also says which one, one-hot, above the
    activation bits.

    With `switch`, the clock of the whole block stands still from the last sum of a product to the next start, and the
    totals stay as they are. Before its first use, a block then needs one start.
    """
    clock = "live" if switch else "clk"
    total, s = widths(rows, columns, take)
    inputs, outputs = pins(rows, neurons)
    groups = rows // 8
    arrays = []
    for a in range(columns * share):
        c, e = divmod(a, share)
        if take == 1:
            read = f"x[{c}]" if share == 1 else f"x[{c}] & chosen[{e}]"
        else:
            read = "1'b1" if share == 1 else f"chosen[{e}]"
        links = [
            f".ck({clock if share == 1 else f'ck[{e}]'})",
            f".x({read})",
            *(f".g{i}(g[{i}])" for i in range(groups)),
            *(f".l{i}(l[{i}]{'' if share == 1 else f' & chosen[{e}]'})" for i in range(8)),
        ]
        links += [f".{o}({o[0]}{o[1:]}_{'w' if share == 1 else 'a'}[{a}])" for o in outputs]
        arrays.append(f"  {name} rom{a} ({', '.join(links)});")
    if share == 1:
        wires = "\n".join(f"  wire [{columns - 1}:0] p{i}_w, n{i}_w;" for i in range(neurons))
    else:
        wires = "\n".join(
            f"  wire [{columns * share - 1}:0] p{i}_a, n{i}_a;\n"
            f"  wire [{columns - 1}:0] p{i}_w, n{i}_w;\n"
            f"  merge merge{i} (.clk({clock}), .p(p{i}_a), .n(n{i}_a), .p_any(p{i}_w), .n_any(n{i}_w));"
            for i in range(neurons)
        )
    each = total + BITS - take
    x_bits = columns * take

    def words(i: int) -> str:
        return f".x(held[{i // HOLD_FOR * x_bits} +: {x_bits}]), " if take > 1 else ""

    adders = "\n".join(
        f"  neuron neuron{i} (.clk({clock}), .shifted(shifted), .p(p{i}_w), .n(n{i}_w), {words(i)}"
        f".first(first[{i // TOGETHER}]), .shift(shift[{i // TOGETHER}]), "
        f".y(y[{(i + 1) * each - 1}:{i * each}]));"
        for i in range(neurons)
    )
    x_top = x_bits + (share if share > 1 else 0) - 1
    late = "" if share == 1 else SHARING.format(columns=x_bits, share=share, top=x_top, clock=clock)
    merge = {"all": columns * share - 1, "columns": columns, "near": NEAR, "groups": share // NEAR}
    merge = "" if share == 1 else MERGE.format(**merge)
    if take == 1:
        neuron = NEURON.format(
            columns=columns - 1, total=total, top=total - 1, s=s - 1, rows=rows, low=BITS - 2, y=each - 1
        )
        state = "output reg first, shift);\n" + (STATE if share == 1 else STATE_LATE)
        gate, comes = GATE.format(clock=clock), "one clock later the sums are added up. x carries one activation bit"
    else:
        # What signed_sum leaves to take off, for all rows. If one pass is all, it is where the total starts.
        less, signs = columns << take, f"{{{take}{{total[{total - 1}]}}}}"
        neuron = NEURON_WORDS.format(
            columns=columns, take=take, x=x_bits - 1, total=total, top=total - 1, s=s, y=each - 1,
            start=(-less * rows if take == BITS else 0) % (1 << total),
            less="" if take == BITS else f" - {total}'d{less}",
            shifted="" if take == BITS else f"shift ? {{{signs}, total[{total - 1}:{take}]}} : ",
            low="" if take == BITS else LOW.format(low=BITS - take - 1, take=take, rows=rows),
            y_low="" if take == BITS else ", low",
        )  # fmt: skip
        state = STATE_WORDS.format(late=1 + (share > 1))
        state += STATE_SHIFT if take < BITS else "  assign shift = 1'b0;\n"
        gate = GATE.format(clock=clock) if take < BITS else "  wire shifted = 1'b0;\n"
        comes = f"{2 + (share > 1)} clocks later the sums are added up. x carries {take} activation bits"
        source = f"x[{x_bits - 1}:0]"
        if share > 1:
            late += HOLD_FIRST.format(bits=x_bits, source=source, clock=clock)
            source = "merging"
        copies = math.ceil(neurons / HOLD_FOR)
        late += HOLD.format(top=copies * x_bits - 1, bits=x_bits, last=copies - 1, source=source, clock=clock)
        merge += HOLD_MODULE
    again, switching = "l[7]", ""
    if switch:
        again, passes = "l[7] & ~done", BITS // take
        counting = (
            PASSES.format(top=passes.bit_length() - 2, last=passes - 1) if passes > 1 else "  wire done = last;\n"
        )
        switching = "  wire live;\n" + counting + SWITCH.format(late=late_clocks(share, take) - 1)
    return (
        f"""{merge}
{neuron}
// One for every {TOGETHER} neurons. The attribute keeps synthesis from merging them into one with a thousand loads.
(* keep_hierarchy *)
module row_state (input clk, top_row, fresh, {state}endmodule

module mlp (input clk, start, input [{x_top}:0] x, output [{neurons * each - 1}:0] y);
  // Which row comes next, one-hot in two parts, is settled while the clock is low. The arrays read it when the clock
  // rises, and {comes} for each array, that of the row.
  reg [7:0] l;
  reg [{groups - 1}:0] g;
  reg fresh;
  wire last = l[7] & g[{groups - 1}];
  wire top_row = l[0] & g[0];
{switching}  always @(negedge {clock}) begin
    l <= start ? 8'd1 : {{l[6:0], {again}}};
    g <= start ? {groups}'d1 : l[7] ? {{g[{groups - 2}:0], g[{groups - 1}]}} : g;
    fresh <= start | fresh & ~last;
  end
  wire [{(neurons - 1) // TOGETHER}:0] first, shift;
  row_state state [{(neurons - 1) // TOGETHER}:0] (.clk({clock}), .top_row(top_row), .fresh(fresh), .first(first),
    .shift(shift));
{gate}{late}{wires}
{chr(10).join(arrays)}
{adders}
endmodule
""",
        total,
        s,
    )


NEURON = """module neuron (input clk, shifted, input [{columns}:0] p, n, input first, shift, output [{y}:0] y);
  reg signed [{top}:0] total;
  reg [{low}:0] low;
  wire signed [{s}:0] sum;
  tree tree (.a({{n, p}}), .q(sum));
  wire signed [{top}:0] kept = first ? {total}'sd0 : shift ? total >>> 1 : total;
  always @(posedge clk) total <= kept + sum;
  // What the halving shifts out, once per {rows} clocks. Its clock stands still in between.
  always @(posedge shifted) low <= {{total[0], low[{low}:1]}};
  assign y = {{total, low}};
endmodule
"""
# For reads of several activation bits. The tree is deep, so there is a register behind it, before its last adder.
NEURON_WORDS = """module neuron (input clk, shifted, input [{columns} - 1:0] p, n, input [{x}:0] x, input first, shift,
               output [{y}:0] y);
  wire [{x}:0] u;
  genvar c;
  generate for (c = 0; c < {columns}; c = c + 1) begin
    wire [{take} - 1:0] own = x[c * {take} +: {take}];
    assign u[c * {take} +: {take}] = {{{take}{{p[c]}}}} & own | {{{take}{{n[c]}}}} & ~own;
  end endgenerate
  wire [{s} - 1:0] a, b;
  tree tree (.a({{n, u}}), .q({{b, a}}));
  reg [{s} - 1:0] a_held, b_held;
  reg [{top}:0] total;
  wire [{top}:0] kept = first ? {total}'d{start} : {shifted}total;
  always @(posedge clk) begin
    a_held <= a;
    b_held <= b;
    total <= kept + a_held + b_held{less};
  end
{low}  assign y = {{total{y_low}}};
endmodule
"""
LOW = """  // What the shift drops, once per {rows} clocks. Its clock stands still in between.
  reg [{low}:0] low;
  always @(posedge shifted) low <= {{total[{take} - 1:0], low}} >> {take};
"""
STATE = """  always @(posedge clk) begin
    first <= top_row & fresh;
    shift <= top_row & ~fresh;
  end
"""
# With a register between arrays and adders, the sums are added up one clock later.
STATE_LATE = """  reg first_early, shift_early;
  always @(posedge clk) begin
    first_early <= top_row & fresh;
    shift_early <= top_row & ~fresh;
    first <= first_early;
    shift <= shift_early;
  end
"""
# A row passes one register between its read and the total, that behind the tree. One more if matrices share.
STATE_WORDS = """output first, shift);
  reg [{late}:0] firsts;
  always @(posedge clk) firsts <= {{firsts, top_row & fresh}};
  assign first = firsts[{late}];
"""
STATE_SHIFT = """  reg [$bits(firsts) - 1:0] shifts;
  always @(posedge clk) shifts <= {shifts, top_row & ~fresh};
  assign shift = shifts[$bits(firsts) - 1];
"""
GATE = """  wire shifted;
  ICGx1_ASAP7_75t_R gate (.CLK({clock}), .ENA(shift[0]), .SE(1'b0), .GCLK(shifted));
"""
# The activations of a row wait until the arrays have read its weights, and longer if matrices share.
HOLD_MODULE = """
// One for every {neurons} neurons. The attribute keeps synthesis from merging them.
(* keep_hierarchy *)
module hold #(parameter BITS = 1) (input clk, input [BITS - 1:0] x, output reg [BITS - 1:0] held);
  always @(posedge clk) held <= x;
endmodule
""".replace("{neurons}", str(HOLD_FOR))
HOLD = """  wire [{top}:0] held;
  hold #({bits}) holds [{last}:0] (.clk({clock}), .x({source}), .held(held));
"""
HOLD_FIRST = """  wire [{bits} - 1:0] merging;
  hold #({bits}) wait_for_merge (.clk({clock}), .x({source}), .held(merging));
"""
# What the matrices that share adders need besides their arrays.
MERGE = """
// Of arrays that stand together. The attribute keeps synthesis, which does not know where they are, from regrouping.
(* keep_hierarchy *)
module any (input [{near} - 1:0] a, output q);
  assign q = |a;
endmodule

// The matrices not in use give zeros, so any of them is the one in use.
module merge (input clk, input [{all}:0] p, n, output reg [{columns} - 1:0] p_any, n_any);
  wire [{columns} * {groups} - 1:0] p_near, n_near;
  any p_or [{columns} * {groups} - 1:0] (.a(p), .q(p_near));
  any n_or [{columns} * {groups} - 1:0] (.a(n), .q(n_near));
  genvar c;
  generate for (c = 0; c < {columns}; c = c + 1) begin
    always @(posedge clk) begin
      p_any[c] <= |p_near[c * {groups} +: {groups}];
      n_any[c] <= |n_near[c * {groups} +: {groups}];
    end
  end endgenerate
endmodule
"""
SHARING = """
  // Only the chosen matrix gets a clock, row selects and activations. One that was just in use gets one clock more and
  // reads nothing, which clears its outputs. So after power-up, each has to be chosen once before its zeros count.
  wire [{share} - 1:0] chosen = x[{top}:{columns}];
  reg [{share} - 1:0] recent;
  always @(negedge {clock}) recent <= chosen;
  wire [{share} - 1:0] ck;
  ICGx1_ASAP7_75t_R turn [{share} - 1:0] (.CLK({clock}), .ENA(chosen | recent), .SE(1'b0), .GCLK(ck));
"""
# The clock of a block that has work. What says so runs on that clock as well, so only the gate is left when it stops.
# After the last row nothing is selected, and the clock goes on until the last sum is in the totals.
SWITCH = """  reg running;
  reg [{late}:0] finishing;
  always @(negedge live) begin
    running <= start | running & ~done;
    finishing <= {{finishing, running}};
  end
  ICGx5_ASAP7_75t_R clock_switch (.CLK(clk), .ENA(start | running | |finishing), .SE(1'b0), .GCLK(live));
"""
PASSES = """  reg [{top}:0] pass;
  wire done = last & pass == {last};
  always @(negedge live) pass <= start ? 0 : pass + last;
"""

TESTBENCH = """`timescale 1ps/1ps
module tb;
  // The clock starts high. An unknown clock gate would else count as an edge and clear what is not clear.
  reg clk = 1, start = 0, done = 0;
{count}  reg [{late}:0] show = 0;
  reg [{c}:0] x = 0, stimulus [0:{last}];
  wire [{y}:0] y;
  integer i;
  mlp dut (.clk(clk), .start(start), .x(x), .y(y));
  always #({clock} / 2) clk = ~clk;
  always @(negedge clk) begin
    show <= {{show, done}};
    if (show[{late}]) $display("y %h", y);
{show_count}  end
  initial begin
    {annotate}
    $readmemh("{hex}", stimulus);
    repeat (4) @(negedge clk);
{wake}    // start comes one clock before the first row, and x with its row.
    for (i = 0; i <= {last} + 1; i = i + 1) begin
{show_held}      if (i == {warm_up}) begin {dump} end
      start <= #{input_delay} i % {period} == 0 && i < {last};
      if (i > 0) x <= #{input_delay} stimulus[i - 1];
      done <= i > 0 && i % {period} == {finished};
      @(negedge clk);
    end
    done <= 0;
    repeat (2 + {late}) @(negedge clk);
    $finish;
  end
endmodule
"""
# Choosing each matrix for a clock clears what its arrays give after power-up.
WAKE = """    for (i = 0; i < {share}; i = i + 1) begin
{start}      x <= #{input_delay} 1 << ({columns} + i);
      @(negedge clk);
    end
"""
# The library cells that have no simulation model. An unknown gate gives no clock. Passed on, it would count as an edge
# and clear what a real one may not.
MODELS = "`timescale 1ps/1ps\n" + "".join(
    f"""module {cell}_ASAP7_75t_R (GCLK, ENA, SE, CLK);
  output GCLK; input ENA, SE, CLK; reg on;
  always @* if (!CLK) on = ENA | SE;
  assign GCLK = CLK & (on === 1'b1);
  specify (CLK => GCLK) = 0; endspecify
endmodule
"""
    for cell in ("ICGx1", "ICGx5")
)


def late_clocks(share: int, take: int) -> int:
    """From the read of a row until it is in the totals."""
    return 1 + (share > 1) + (take > 1)


def pack(values: np.ndarray, width: int) -> int:
    return sum((int(v) % (1 << width)) << (width * i) for i, v in enumerate(values))


def stimulus(x: np.ndarray, rows: int, chosen: list[int] | None = None, take: int = 1) -> list[int]:
    """Words for port x: one bit of each array's activation, row after row, for bit after bit. Or `take` bits at a time.

    `chosen` says for each vector which of the matrices that share adders it goes to.
    """
    v, n = x.shape
    passes = BITS // take
    bits = (x[:, None, :] >> take * np.arange(passes)[None, :, None] & (1 << take) - 1).reshape(v, passes, -1, rows)
    words = [pack(b, take) for b in bits.transpose(0, 1, 3, 2).reshape(-1, n // rows)]
    if chosen is None:
        return words
    return [word | 1 << (n // rows * take + chosen[i // (passes * rows)]) for i, word in enumerate(words)]


def testbench(
    out: Path,
    x: np.ndarray,
    rows: int,
    y_bits: int,
    clock: int = 4000,
    annotate: str = "",
    dump: str = "",
    warm_up: int = -1,
    input_delay: int = 55,
    chosen: list[int] | None = None,
    share: int = 1,
    take: int = 1,
    switch: bool = False,
    pause: np.ndarray | None = None,
) -> str:
    """`pause` has the words on port x between two products, and after the last.

    A block with a switch must then still show the result when the next product starts, and says how many clocks it got.
    """
    clocks, x_bits, late = BITS // take * rows, x.shape[1] // rows * take, late_clocks(share, take) - 1
    words = stimulus(x, rows, chosen, take)
    pause = [] if pause is None else [int(word) for word in pause]
    words = [word for i in range(0, len(words), clocks) for word in words[i : i + clocks] + pause]
    period = clocks + len(pause)
    counted = switch and pause
    (out / "x.hex").write_text("".join(f"{v:x}\n" for v in words))
    return TESTBENCH.format(
        c=x_bits + (share if share > 1 else 0) - 1,
        late=late,
        wake=WAKE.format(
            share=share,
            columns=x_bits,
            input_delay=input_delay,
            start=f"      start <= #{input_delay} 1;\n" if switch else "",
        )
        if share > 1
        else "",
        last=len(words) - 1,
        y=y_bits - 1,
        clock=clock,
        hex=out / "x.hex",
        period=period,
        finished=clocks % period,
        count="  integer clocks = 0;\n  always @(posedge dut.live) clocks <= clocks + 1;\n" if counted else "",
        show_count='    if (show[{0}]) $display("clocks %0d", clocks);\n'.format(late) if counted else "",
        show_held=f'      if (i > 0 && i % {period} == 0) $display("y %h\\nclocks %0d", y, clocks);\n'
        if counted
        else "",
        annotate=annotate,
        dump=dump,
        warm_up=warm_up,
        input_delay=input_delay,
    )


def results(log: str) -> list[int]:
    return [int(line[2:], 16) for line in log.splitlines() if line.startswith("y ") and "x" not in line.lower()]


def clocks_used(log: str) -> list[int]:
    """How often the clock of a block with a switch ticked between two results: during a product, during a pause, ..."""
    return np.diff([int(line[7:]) for line in log.splitlines() if line.startswith("clocks ")]).tolist()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--library", type=Path, default=LOGIC / "platforms/asap7")
    p.add_argument("--timing", type=Path, default=HERE / "timing.json", help="what read.py measured")
    p.add_argument("--rows", type=int, default=64)
    p.add_argument("--inputs", type=int, default=2560)
    p.add_argument("--neurons", type=int, default=64)
    p.add_argument("--share", type=int, default=1, help="matrices that take turns on the adders")
    p.add_argument("--take", type=int, choices=[1, 2, 4, 8], default=1, help="activation bits that a read is for")
    p.add_argument("--switch", action="store_true", help="stop the clock of the block between products")
    p.add_argument(
        "--utilization", type=float, default=70, help="cell area over the area left between the arrays, percent"
    )
    p.add_argument("--period-ns", type=float, default=0.7)
    p.add_argument("--across", type=int, default=0, help="arrays side by side; 0 for a square block")
    p.add_argument("--band", type=float, default=35, help="with --share, percent of the cells' room across the middle")
    p.add_argument("--max-layer", default="M7")
    p.add_argument("--stop", choices=["simulate", "synth", "global", "detailed"], default="global")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--out", type=Path, default=HERE / "out")
    a = p.parse_args()
    if a.share > 1 and a.share % NEAR:
        p.error(f"--share must be a multiple of {NEAR}")
    columns = a.inputs // a.rows
    tag = (
        f"rom_r{a.rows}_{a.inputs}x{a.neurons}"
        + (f"x{a.share}" if a.share > 1 else "")
        + (f"_b{a.take}" if a.take > 1 else "")
        + ("_off" if a.switch else "")
        + f"_u{a.utilization:g}"
        + (f"_{a.max_layer}" if a.max_layer != "M7" else "")
        + (f"_a{a.across}" if a.across else "")
    )
    out = (a.out / tag).resolve()
    out.mkdir(parents=True, exist_ok=True)
    timing = json.loads(a.timing.read_text())[str(a.rows)]
    name = f"rom{a.rows}x{a.neurons}"
    w = weights("ternary", a.neurons, a.inputs * a.share)
    np.save(out / "weights.npy", w)
    write_views(out, name, a.rows, a.neurons, timing)
    write_model(out, name, a.rows, a.neurons, w, timing)

    if a.take == 1:
        signs = np.repeat([[1, -1]], columns, axis=1)
        module = lower_parallel(QuantizedMLP(1, (Layer(signs, np.array([0]), 2),)), share_levels=0, adders="cells")
        text = export_systemverilog(module, out, "tree").read_text()
        text = text[: text.index("module mlp(")].replace("module mlp_l0_n0(", "module tree(")  # its top comes last
    else:
        text = export_systemverilog(signed_sum(columns, a.take), out, "tree").read_text()
    sv, total, _ = top(name, a.rows, a.neurons, columns, a.share, a.take, a.switch)
    (out / "block.sv").write_text(text + sv)
    each = total + BITS - a.take
    y_bits = a.neurons * each
    # Random activations for every matrix, straight after one another. Then the first again, with the largest sums.
    x = np.random.default_rng(2).integers(0, 1 << BITS, size=(a.share + 1, a.inputs))
    x[-1] = (1 << BITS) - 1
    chosen = [*range(a.share), 0] if a.share > 1 else None
    (out / "models.v").write_text(MODELS)
    pause = None
    if a.switch:  # port x goes on changing between products
        rng, x_bits = np.random.default_rng(4), columns * a.take
        pause = [int(rng.integers(1 << 62)) % (1 << x_bits) for _ in range(PAUSE)]
        if a.share > 1:
            pause = [word | 1 << x_bits + int(rng.integers(a.share)) for word in pause]
    bench = testbench(out, x, a.rows, y_bits, chosen=chosen, share=a.share, take=a.take, switch=a.switch, pause=pause)
    (out / "tb.v").write_text(bench)
    subprocess.run(
        [
            "iverilog",
            "-g2012",
            "-DROM_DELAY=1",
            "-s",
            "tb",
            "-o",
            "tb.vvp",
            "tb.v",
            "models.v",
            "block.sv",
            f"{name}.v",
        ],
        cwd=out,
        check=True,
    )
    log = subprocess.run(["vvp", "-n", "tb.vvp"], cwd=out, check=True, capture_output=True, text=True).stdout
    y = [row @ expert(w, a.rows, a.share, e).T for row, e in zip(x, chosen or [0, 0], strict=True)]
    expected = [pack(row, each) for row in y for _ in range(1 + a.switch)]  # with a switch, before and after a pause
    if results(log) != expected:
        raise SystemExit(f"{tag}: the hardware does not compute what the golden model does")
    if a.switch:
        # One clock for the start, one for each row, and those until the last row is in the totals.
        product = 1 + BITS // a.take * a.rows + late_clocks(a.share, a.take)
        if clocks_used(log)[1::2] != [product] * (len(x) - 1) or any(clocks_used(log)[::2]):
            raise SystemExit(f"{tag}: the clock does not run for {product} clocks per product: {clocks_used(log)}")
    if a.stop == "simulate":
        return

    (out / "synth.sv").write_text((out / f"{name}_empty.v").read_text() + (out / "block.sv").read_text())
    net = synthesize(out / "synth.sv", out, a.library.resolve())
    size = macro_size(a.rows, a.neurons)
    result = {
        "case": tag,
        "rows": a.rows,
        "weights": w.size,
        "share": a.share,
        "take": a.take,
        "switch": a.switch,
        "arrays": columns * a.share,
        "array_um2": round(size["um2"], 2),
        "drawn_um2": round(size["array_um2"], 2),
    }
    if a.stop == "synth":
        print(json.dumps(result))
        return
    env = {
        **os.environ,
        "PLATFORM_DIR": str(a.library.resolve()),
        "NET": str(net),
        "OUT": str(out),
        "PERIOD_NS": str(a.period_ns),
        "UTILIZATION": str(a.utilization),
        "DENSITY": str(min(a.utilization / 100 + 0.08, 0.95)),
        "THREADS": str(a.threads),
        "STOP": a.stop,
        "MAX_ROUTING_LAYER": a.max_layer,
        "MACRO": name,
        "ARRAYS": str(columns * a.share),
        "BANKS": str(int(a.share > 1)),
        "ACROSS": str(a.across),
        "BAND": str(a.band),
        "ARRAY_W": str(size["width"]),
        "ARRAY_H": str(size["height"]),
    }
    log = out / "layout.log"
    with log.open("w") as f:
        code = subprocess.run(
            ["openroad", "-no_splash", "-exit", HERE / "block.tcl"], env=env, stdout=f, stderr=subprocess.STDOUT
        ).returncode
    text = log.read_text()
    result |= {
        "exit": code,
        **{k: json.loads(v) for _, k, v in (line.split() for line in text.splitlines() if line.startswith("RESULT "))},
    }
    usage = re.findall(r"^Total\s+(\d+)\s+(\d+)\s+[\d.]+%\s+\d+ /\s*\d+ /\s*(\d+)", text, re.M)
    if usage:
        resource, demand, overflow = (int(n) for n in usage[-1])
        result |= {"tracks_used": round(demand / resource, 3), "overflow": overflow}
    for key, line in (
        ("global_wire_um", r"GRT-0018\] Total wirelength: (\d+) um"),
        ("routed_wire_um", r"^Total wire length = (\d+) um"),
        ("violations", r"Completing 100% with (\d+) violations"),
    ):
        if found := re.findall(line, text, re.M):
            result[key] = int(found[-1])
    if "core_um2" in result:
        result["um2_per_weight"] = round(result["core_um2"] / w.size, 4)
    (out / "result.json").write_text(json.dumps(result))
    print(json.dumps(result), flush=True)
    if code:
        raise SystemExit(f"the layout failed, see {log}")
    if result.get("overflow"):
        raise SystemExit("the wires do not fit, try a lower --utilization")
    # A slower clock does not help against this, and the simulation would not notice.
    if result.get("global_routed_hold_slack_ps", 0) < 0:
        raise SystemExit("an input of an array or a register changes too early")


if __name__ == "__main__":
    main()
