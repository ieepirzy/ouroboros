# Experiment: xDSL → CIRCT at scale

One of the two probes left open by [ADR 0001](../../docs/adr/0001-ir-framework.md). Run on 2026-12-14.

**Question:** does the xDSL → `circt-opt` → SystemVerilog path hold up at the size of Phase I designs and beyond?

**Answer:** yes through about a million weights in a single flat module on an 8 GB machine, with time and memory growing in a straight line. Larger designs must be emitted in pieces.

## What was built

[emit.py](emit.py) builds a fully spatial MLP with random 4-bit weights and 8-bit activations in xDSL, as one flat `hw.module` of `comb` operations: one multiply by a constant per nonzero weight and one variadic add per neuron. [vectors.py](vectors.py) is an integer reference in numpy. [run.py](run.py) times each stage and records peak memory.

```sh
pip install xdsl==0.79.0 numpy
nix shell nixpkgs#circt nixpkgs#iverilog
python3 run.py                       # default sizes; LIMIT=seconds per stage
python3 run.py 64-16-10 784-128-10   # chosen sizes
```

## Results

xDSL 0.79.0, CIRCT 1.164.0, Python 3.13, 2 cores, 7 GB RAM.

| Layers | Weights | IR ops | Emit time | Emit memory | MLIR text | `circt-opt` time | `circt-opt` memory | SystemVerilog |
|---|---|---|---|---|---|---|---|---|
| 64-16-10 (digit classifier) | 1,184 | 1,358 | 0.3 s | 46 MB | 0.1 MB | 0.2 s | 66 MB | 0.1 MB |
| 784-128-10 (MNIST MLP) | 101,632 | 97,589 | 4.9 s | 200 MB | 4.6 MB | 1.6 s | 153 MB | 4.3 MB |
| 1024-1024 | 1,048,576 | 986,119 | 51 s | 1.6 GB | 50 MB | 17 s | 0.9 GB | 45 MB |

Per weight, at the largest size: about 49 µs and 1.5 kB to emit, 16 µs and 0.9 kB in `circt-opt`, and 48 bytes of MLIR text.

Correctness, simulated with Icarus Verilog against the numpy reference:

| Design | Vectors | Mismatches |
|---|---|---|
| 64-16-10 | 200 | 0 |
| 64-16-10 against a reference with one weight changed (negative control) | 200 | 35 |
| 784-128-10 | 50 | 0 |

## Reading

1. **Both Phase I targets are comfortable.** The classifier takes under a second end to end and the 100k-weight MLP about seven.
2. **Cost is linear in weights**, so there is no cliff, only a slope.
3. **A flat module stops being practical somewhere past a few million weights.** Extrapolating the slope, 100 million weights in one module would need about 80 minutes and about 150 GB to emit. Designs of that size have to be emitted as many modules, written out as they are built, and passed to CIRCT as separate files. The [ROM probe](../ir-rom/README.md) shows the mechanism that makes separate files possible (`hw.module.extern`); doing it at that size is not yet demonstrated.
4. **CIRCT is not the bottleneck.** It is about three times faster than the Python side and uses less memory.
5. **CIRCT emits `a * constant` as written.** It does not turn a constant multiply into shifts and adds. That is ours to do before the hand-off, as ADR 0001 already says.

## Limits

- 2048-2048 (4.2 million weights) was not run: by the slope it needs about 6 GB to emit, on a 7 GB machine.
- Simulating the 100k-weight design took 93 seconds for 50 vectors in Icarus Verilog. Phase I will want Verilator.
- The numerics here are a placeholder (no saturation, fixed shift). The real ones belong to the numerics spec.
- Nothing was synthesized or placed. This probe is about the IR path only.
