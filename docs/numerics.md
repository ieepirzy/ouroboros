# Numerics specification, version 0

This document defines what the hardware computes, bit for bit. The golden model in [`ouroboros/golden/`](../ouroboros/golden/) is its executable form, and where the two disagree the golden model is a bug. Requirements: `NUM-01` to `NUM-03`.

Version 0 covers linear layers and ReLU, which is everything the Phase I models use. It is integer-only: no floating-point value exists anywhere in the hardware.

## Formats

| Value | Format |
|---|---|
| Model input | Unsigned integer of a declared width `in_bits` |
| Hidden activation | Unsigned integer of the producing layer's `out_bits` |
| Weight | Signed two's-complement integer of the layer's `weight_bits` |
| Bias | Signed integer at accumulator scale |
| Accumulator | Signed two's-complement integer of a derived width (below) |
| Model output | The last layer's accumulators, unchanged |

A value outside its declared format is an error in the model, not something to wrap or clip. The golden model raises on it.

Scales (the real number each integer stands for) are not part of this specification. They belong to the quantizer. Hardware sees integers and shifts only.

## A layer

For a layer with weights `W`, bias `b`, input `x`:

1. **Accumulate.** `acc = W·x + b`, exactly.
2. **ReLU.** `r = max(acc, 0)`.
3. **Requantize.** `y = min((r + 2^(shift−1)) >> shift, 2^out_bits − 1)` for `shift > 0`, and `y = min(r, 2^out_bits − 1)` for `shift = 0`.

The last layer stops after step 1.

In words, step 3 divides by `2^shift`, rounds to the nearest integer with halves rounded up, and saturates at the largest representable activation. Because ReLU comes first the value is never negative, so "halves up" needs no rule for negative numbers and there is no lower saturation.

A model's prediction is the index of its largest output. Ties go to the lowest index.

## Accumulator width (`NUM-03`)

The accumulator never overflows. Its width is the smallest signed width that holds every value the sum can take, and because the weights are constants that range is computed from their actual values:

```
hi = max over neurons of ( x_max · Σ positive weights + bias )
lo = min over neurons of ( x_max · Σ negative weights + bias )
width = smallest w with −2^(w−1) ≤ lo and hi ≤ 2^(w−1) − 1
```

where `x_max = 2^in_bits − 1`. One width is used for all neurons of a layer.

This is tighter than the usual bound from fan-in and bit widths, and it is exact: the test suite checks by brute force that both ends are reached. For the digit classifier with 4-bit weights it gives 13 and 10 bits; the generic bound would give 16 and 13.

Intermediate sums inside an adder tree may use narrower widths, as long as the final value is exact. That is an implementation choice and is checked against the golden model like everything else.

## The golden model is checked too

The golden forward pass is compared, for exact equality, with three independent implementations of the rules above:

- arbitrary-precision Python integers, one element at a time;
- float64 arithmetic in numpy, using division and floor in place of shifts;
- PyTorch in float64.

Exact equality is the right test because every value is an integer far below 2^53, so float64 represents all of them exactly. There is no tolerance.

Separately, each rule has been broken on purpose (round down in place of half up, no saturation, no ReLU, the bias left out of the width) and the suite fails each time.

## The Phase I model

An 8×8 handwritten-digit classifier, 64 → 16 → 10, 1,184 weights and 26 biases. Inputs are the dataset's pixel values, integers 0 to 16, so `in_bits = 5`. Trained in floating point with scikit-learn, then quantized after training by [`ouroboros/quantize.py`](../ouroboros/quantize.py). Regenerate with `python scripts/make_digits_model.py`.

Accuracy on 540 held-out images (`QUA-01`):

| Model | Correct | Accuracy | Accumulator widths |
|---|---|---|---|
| Floating point | 519 | 96.1% | n/a |
| 8-bit weights, 8-bit activations | 520 | 96.3% | 17, 19 |
| 4-bit weights, 4-bit activations | 487 | 90.2% | 13, 10 |

The 4-bit model loses six points. That is the quantizer, which in version 0 is deliberately naive: one scale per layer and no retraining. Closing the gap is Phase I work (`CMP-05`) and does not change this specification.

## Bit-serial evaluation

It gives the same integers, so it needs no new numerics, only a schedule. With `x[t]` for bit `t` of every input, `W @ x` is the sum over `t` of `2^t * (W @ x[t])`. [ouroboros/lower/serial.py](../ouroboros/lower/serial.py) takes the lowest bit first:

```
total = bias + rounding offset
for t in 0 .. B-1:
    sum   = total + W @ x[t]
    bit t of the accumulator = sum mod 2
    total = floor(sum / 2)
accumulator = 2^B * total + its low B bits
```

Nothing is rounded away. The halving moves a bit that can no longer change out of the way.

## Not in version 0

- Signed activations, and therefore rounding of negative values.
- Any operation other than a linear layer and ReLU.
- Approximations of nonlinear functions (`NUM-04`, Phase II).
- Values wider than 62 bits. The golden model holds values in 64-bit integers and refuses anything wider.
