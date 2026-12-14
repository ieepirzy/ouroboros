"""Layer with bf16-like constant weights: 8 significant bits, sign, and a free binary exponent."""
import random, sys
n_in, n_out, abits, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
rng = random.Random(seed)
EXP = 8
def csd(v):
    out, k = [], 0
    while v:
        if v & 1:
            d = 2 - (v & 3); out.append((k, d)); v -= d
        v >>= 1; k += 1
    return out
ow = abits + 8 + EXP + (n_in - 1).bit_length() + 1
L = [f"module layer(input [{n_in*abits-1}:0] x, output [{n_out*ow-1}:0] y);"]
for j in range(n_in):
    L.append(f"  wire signed [{ow-1}:0] x{j} = {{1'b0, x[{j*abits+abits-1}:{j*abits}]}};")
digits = 0
for i in range(n_out):
    terms = []
    for j in range(n_in):
        m, e, s = rng.randint(128, 255), rng.randint(0, EXP - 1), rng.choice([-1, 1])
        for k, d in csd(m):
            digits += 1
            terms.append(("+" if d * s > 0 else "-") + f"(x{j} <<< {k + e})")
    L.append(f"  assign y[{i*ow+ow-1}:{i*ow}] = 0 {' '.join(terms)};")
L.append("endmodule"); print("\n".join(L))
print(f"weights={n_in*n_out} csd_digits_per_weight={digits/(n_in*n_out):.2f}", file=sys.stderr)
