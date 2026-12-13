"""Emit one fully spatial layer y = W x with constant weights, as plain Verilog."""
import random, sys
mode, n_in, n_out, abits, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
rng = random.Random(seed)
def weight():
    if mode == "ternary":
        return rng.choices([-1, 0, 1], weights=[0.3, 0.4, 0.3])[0]
    return rng.randint(-8, 7)  # 4-bit signed
W = [[weight() for _ in range(n_in)] for _ in range(n_out)]
ow = abits + 4 + (n_in - 1).bit_length() + 1
L = [f"module layer(input [{n_in*abits-1}:0] x, output [{n_out*ow-1}:0] y);"]
for j in range(n_in):
    L.append(f"  wire signed [{ow-1}:0] x{j} = {{1'b0, x[{j*abits+abits-1}:{j*abits}]}};")
    if mode != "ternary":  # odd multiples computed once per input, shared by every neuron
        L += [f"  wire signed [{ow-1}:0] x{j}_3 = x{j} + (x{j} <<< 1);",
              f"  wire signed [{ow-1}:0] x{j}_5 = x{j} + (x{j} <<< 2);",
              f"  wire signed [{ow-1}:0] x{j}_7 = (x{j} <<< 3) - x{j};"]
def term(j, w):
    a = abs(w); s = 0
    while a % 2 == 0: a //= 2; s += 1
    base = f"x{j}" if a == 1 else f"x{j}_{a}"
    return ("-" if w < 0 else "+") + (f"({base} <<< {s})" if s else base)
for i, row in enumerate(W):
    terms = [term(j, w) for j, w in enumerate(row) if w != 0]
    L.append(f"  assign y[{i*ow+ow-1}:{i*ow}] = 0 {' '.join(terms)};")
L.append("endmodule")
print("\n".join(L))
nz = sum(1 for r in W for w in r if w)
print(f"weights={n_in*n_out} nonzero={nz}", file=sys.stderr)
