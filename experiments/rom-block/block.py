"""Lay out a ternary layer whose weights sit in mask ROM: arrays as macros, adders and running totals as cells.

Every clock reads one row of every array for one bit of the activations. Each neuron adds what its bit lines say and
keeps a running total. Checks the hardware against the golden model, maps it with Yosys and places and routes it with
OpenROAD. Prints one line of JSON. See README.md.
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

HERE = Path(__file__).resolve().parent
LOGIC = HERE.parent / "wide-layer-layout"
sys.path.insert(0, str(LOGIC))

from read import WAIT  # noqa: E402
from run import synthesize, weights  # noqa: E402

from ouroboros.backend import export_systemverilog  # noqa: E402
from ouroboros.golden import Layer, QuantizedMLP  # noqa: E402
from ouroboros.lower import lower_parallel  # noqa: E402

BITS = 8
TOGETHER = 8  # neurons that share control registers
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


def top(name: str, rows: int, neurons: int, columns: int, share: int = 1) -> tuple[str, int, int]:
    """The block around the arrays, in SystemVerilog. Returns it with the widths of a total and of one row's sum.

    With `share`, that many matrices take turns on the adders. Port x then also says which one, one-hot, above the
    activation bits.
    """
    # The total is halved after each bit, so it stays below twice one bit's sum.
    total = 1 + math.ceil(math.log2(2 * rows * columns + 1))
    s = 1 + math.ceil(math.log2(columns + 1))
    inputs, outputs = pins(rows, neurons)
    groups = rows // 8
    arrays = []
    for a in range(columns * share):
        c, e = divmod(a, share)
        links = [
            f".ck({'clk' if share == 1 else f'ck[{e}]'})",
            f".x(x[{c}]{'' if share == 1 else f' & chosen[{e}]'})",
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
            f"  merge merge{i} (.clk(clk), .p(p{i}_a), .n(n{i}_a), .p_any(p{i}_w), .n_any(n{i}_w));"
            for i in range(neurons)
        )
    each = total + BITS - 1
    adders = "\n".join(
        f"  neuron neuron{i} (.clk(clk), .shifted(shifted), .p(p{i}_w), .n(n{i}_w), "
        f".first(first[{i // TOGETHER}]), .shift(shift[{i // TOGETHER}]), "
        f".y(y[{(i + 1) * each - 1}:{i * each}]));"
        for i in range(neurons)
    )
    late = "" if share == 1 else SHARING.format(columns=columns, share=share, top=columns + share - 1)
    x_bits = columns + (share if share > 1 else 0)
    merge = {"all": columns * share - 1, "columns": columns, "near": NEAR, "groups": share // NEAR}
    merge = "" if share == 1 else MERGE.format(**merge)
    state = STATE if share == 1 else STATE_LATE
    return (
        f"""{merge}
module neuron (input clk, shifted, input [{columns - 1}:0] p, n, input first, shift, output [{total + BITS - 2}:0] y);
  reg signed [{total - 1}:0] total;
  reg [{BITS - 2}:0] low;
  wire signed [{s - 1}:0] sum;
  tree tree (.a({{n, p}}), .q(sum));
  wire signed [{total - 1}:0] kept = first ? {total}'sd0 : shift ? total >>> 1 : total;
  always @(posedge clk) total <= kept + sum;
  // What the halving shifts out, once per {rows} clocks. Its clock stands still in between.
  always @(posedge shifted) low <= {{total[0], low[{BITS - 2}:1]}};
  assign y = {{total, low}};
endmodule

// One for every {TOGETHER} neurons. The attribute keeps synthesis from merging them into one with a thousand loads.
(* keep_hierarchy *)
module row_state (input clk, top_row, fresh, output reg first, shift);
{state}endmodule

module mlp (input clk, start, input [{x_bits - 1}:0] x, output [{neurons * (total + BITS - 1) - 1}:0] y);
  // Which row comes next, one-hot in two parts, is settled while the clock is low. The arrays read it when the clock
  // rises, and one clock later the sums are added up. x carries one activation bit for each array, that of the row.
  reg [7:0] l;
  reg [{groups - 1}:0] g;
  reg fresh;
  wire last = l[7] & g[{groups - 1}];
  wire top_row = l[0] & g[0];
  always @(negedge clk) begin
    l <= start ? 8'd1 : {{l[6:0], l[7]}};
    g <= start ? {groups}'d1 : l[7] ? {{g[{groups - 2}:0], g[{groups - 1}]}} : g;
    fresh <= start | fresh & ~last;
  end
  wire [{(neurons - 1) // TOGETHER}:0] first, shift;
  row_state state [{(neurons - 1) // TOGETHER}:0] (.clk(clk), .top_row(top_row), .fresh(fresh), .first(first),
    .shift(shift));
  wire shifted;
  ICGx1_ASAP7_75t_R gate (.CLK(clk), .ENA(shift[0]), .SE(1'b0), .GCLK(shifted));
{late}{wires}
{chr(10).join(arrays)}
{adders}
endmodule
""",
        total,
        s,
    )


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
  always @(negedge clk) recent <= chosen;
  wire [{share} - 1:0] ck;
  ICGx1_ASAP7_75t_R turn [{share} - 1:0] (.CLK(clk), .ENA(chosen | recent), .SE(1'b0), .GCLK(ck));
"""

TESTBENCH = """`timescale 1ps/1ps
module tb;
  // The clock starts high. An unknown clock gate would else count as an edge and clear what is not clear.
  reg clk = 1, start = 0, done = 0;
  reg [{late}:0] show = 0;
  reg [{c}:0] x = 0, stimulus [0:{last}];
  wire [{y}:0] y;
  integer i;
  mlp dut (.clk(clk), .start(start), .x(x), .y(y));
  always #({clock} / 2) clk = ~clk;
  always @(negedge clk) begin
    show <= {{show, done}};
    if (show[{late}]) $display("y %h", y);
  end
  initial begin
    {annotate}
    $readmemh("{hex}", stimulus);
    repeat (4) @(negedge clk);
{wake}    // start comes one clock before the first row, and x with its row.
    for (i = 0; i <= {last} + 1; i = i + 1) begin
      if (i == {warm_up}) begin {dump} end
      start <= #{input_delay} i % {clocks} == 0 && i < {last};
      if (i > 0) x <= #{input_delay} stimulus[i - 1];
      done <= i > 0 && i % {clocks} == 0;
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
      x <= #{input_delay} 1 << ({columns} + i);
      @(negedge clk);
    end
"""
# The one library cell that has no simulation model.
MODELS = """`timescale 1ps/1ps
module ICGx1_ASAP7_75t_R (GCLK, ENA, SE, CLK);
  output GCLK; input ENA, SE, CLK; reg on;
  always @* if (!CLK) on = ENA | SE;
  assign GCLK = CLK & on;
  specify (CLK => GCLK) = 0; endspecify
endmodule
"""


def pack(values: np.ndarray, width: int) -> int:
    return sum((int(v) % (1 << width)) << (width * i) for i, v in enumerate(values))


def stimulus(x: np.ndarray, rows: int, chosen: list[int] | None = None) -> list[int]:
    """Words for port x: one bit of each array's activation, row after row, for bit after bit.

    `chosen` says for each vector which of the matrices that share adders it goes to.
    """
    v, n = x.shape
    bits = (x[:, None, :] >> np.arange(BITS)[None, :, None] & 1).reshape(v, BITS, n // rows, rows)
    words = [pack(b, 1) for b in bits.transpose(0, 1, 3, 2).reshape(-1, n // rows)]
    if chosen is None:
        return words
    return [word | 1 << (n // rows + chosen[i // (BITS * rows)]) for i, word in enumerate(words)]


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
) -> str:
    words = stimulus(x, rows, chosen)
    (out / "x.hex").write_text("".join(f"{v:x}\n" for v in words))
    return TESTBENCH.format(
        c=x.shape[1] // rows + (share if share > 1 else 0) - 1,
        late=int(share > 1),
        wake=WAKE.format(share=share, columns=x.shape[1] // rows, input_delay=input_delay) if share > 1 else "",
        last=len(words) - 1,
        y=y_bits - 1,
        clock=clock,
        hex=out / "x.hex",
        clocks=BITS * rows,
        annotate=annotate,
        dump=dump,
        warm_up=warm_up,
        input_delay=input_delay,
    )


def results(log: str) -> list[int]:
    return [int(line[2:], 16) for line in log.splitlines() if line.startswith("y ") and "x" not in line[2:]]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--library", type=Path, default=LOGIC / "platforms/asap7")
    p.add_argument("--timing", type=Path, default=HERE / "timing.json", help="what read.py measured")
    p.add_argument("--rows", type=int, default=64)
    p.add_argument("--inputs", type=int, default=2560)
    p.add_argument("--neurons", type=int, default=64)
    p.add_argument("--share", type=int, default=1, help="matrices that take turns on the adders")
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

    signs = np.repeat([[1, -1]], columns, axis=1)
    module = lower_parallel(QuantizedMLP(1, (Layer(signs, np.array([0]), 2),)), share_levels=0, adders="cells")
    text = export_systemverilog(module, out, "tree").read_text()
    text = text[: text.index("module mlp(")].replace("module mlp_l0_n0(", "module tree(")  # its top comes last
    sv, total, _ = top(name, a.rows, a.neurons, columns, a.share)
    (out / "block.sv").write_text(text + sv)
    y_bits = a.neurons * (total + BITS - 1)
    x = np.random.default_rng(2).integers(0, 1 << BITS, size=(2, a.inputs))
    x[1] = (1 << BITS) - 1  # the largest sums
    chosen = None
    if a.share > 1:  # every matrix, straight after one another, and back to the first
        chosen = [*range(a.share), 0]
        x = x[np.arange(len(chosen)) % len(x)]
    (out / "models.v").write_text(MODELS)
    (out / "tb.v").write_text(testbench(out, x, a.rows, y_bits, chosen=chosen, share=a.share))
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
    if results(log) != [pack(row, total + BITS - 1) for row in y]:
        raise SystemExit(f"{tag}: the hardware does not compute what the golden model does")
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


if __name__ == "__main__":
    main()
