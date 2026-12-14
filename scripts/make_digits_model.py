"""Train the Phase I digit classifier (64 -> 16 -> 10) and quantize it.

Writes models/digits_float.npz (float weights and the data split) and models/digits_w{W}a{A}.json.
Deterministic for a given scikit-learn version. Usage: make_digits_model.py [WEIGHT_BITS ACT_BITS]
"""

import sys
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

from ouroboros.quantize import quantize_mlp

MODELS = Path(__file__).resolve().parent.parent / "models"
IN_BITS = 5  # pixel values are integers 0..16


def float_logits(x, weights, biases):
    a = np.asarray(x, dtype=np.float64)
    for k, (w, b) in enumerate(zip(weights, biases, strict=True)):
        a = a @ w.T + b
        if k < len(weights) - 1:
            a = np.maximum(a, 0.0)
    return a


def main():
    weight_bits, act_bits = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (4, 4)
    digits = load_digits()
    x = digits.data.astype(np.int64)
    x_train, x_test, y_train, y_test = train_test_split(
        x, digits.target, test_size=0.3, random_state=0, stratify=digits.target
    )
    clf = MLPClassifier(hidden_layer_sizes=(16,), activation="relu", max_iter=2000, random_state=0)
    clf.fit(x_train, y_train)
    weights = [w.T.copy() for w in clf.coefs_]
    biases = [b.copy() for b in clf.intercepts_]
    model = quantize_mlp(weights, biases, x_train, IN_BITS, weight_bits, act_bits)

    MODELS.mkdir(exist_ok=True)
    np.savez_compressed(
        MODELS / "digits_float.npz",
        w0=weights[0],
        b0=biases[0],
        w1=weights[1],
        b1=biases[1],
        x_test=x_test,
        y_test=y_test,
    )
    (MODELS / f"digits_w{weight_bits}a{act_bits}.json").write_text(model.to_json() + "\n")

    float_acc = float((float_logits(x_test, weights, biases).argmax(1) == y_test).mean())
    int_acc = float((model.predict(x_test) == y_test).mean())
    print(
        f"weights w{weight_bits} activations a{act_bits}: float {float_acc:.4f}, quantized {int_acc:.4f}, "
        f"test n={len(y_test)}, shifts {[layer.shift for layer in model.layers]}, "
        f"accumulator widths {model.accumulator_widths()}"
    )


if __name__ == "__main__":
    main()
