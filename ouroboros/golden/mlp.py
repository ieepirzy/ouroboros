"""A quantized multilayer perceptron and its golden forward pass."""

import json
from dataclasses import dataclass

import numpy as np

from ouroboros.golden.numerics import accumulator_width, linear, relu, requantize

FORMAT = "ouroboros.quantized-mlp/0"


@dataclass(frozen=True)
class Layer:
    """One linear layer. `shift` and `out_bits` describe the requantization after ReLU.

    The last layer of a model has no ReLU or requantization: its accumulators are the model's outputs.
    """

    weights: np.ndarray  # (neurons, fan_in), signed `weight_bits`-bit integers
    bias: np.ndarray  # (neurons,), signed integers at accumulator scale
    weight_bits: int
    shift: int = 0
    out_bits: int = 0


@dataclass(frozen=True)
class QuantizedMLP:
    in_bits: int  # inputs are unsigned integers of this width
    layers: tuple[Layer, ...]

    def layer_in_bits(self, k: int) -> int:
        return self.in_bits if k == 0 else self.layers[k - 1].out_bits

    def accumulator_widths(self) -> list[int]:
        return [
            accumulator_width(layer.weights, layer.bias, self.layer_in_bits(k)) for k, layer in enumerate(self.layers)
        ]

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Output accumulators (logits) for a batch of inputs. Exact."""
        a = np.asarray(x, dtype=np.int64)
        for k, layer in enumerate(self.layers):
            acc = linear(a, layer.weights, layer.bias, self.layer_in_bits(k), layer.weight_bits)
            if k == len(self.layers) - 1:
                return acc
            a = requantize(relu(acc), layer.shift, layer.out_bits)
        raise ValueError("model has no layers")

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Index of the largest output. Ties go to the lowest index."""
        return np.argmax(self.forward(x), axis=1)

    def to_json(self) -> str:
        return json.dumps(
            {
                "format": FORMAT,
                "in_bits": self.in_bits,
                "layers": [
                    {
                        "weight_bits": layer.weight_bits,
                        "shift": layer.shift,
                        "out_bits": layer.out_bits,
                        "weights": layer.weights.tolist(),
                        "bias": layer.bias.tolist(),
                    }
                    for layer in self.layers
                ],
            },
            indent=1,
        )

    @staticmethod
    def from_json(text: str) -> "QuantizedMLP":
        data = json.loads(text)
        if data.get("format") != FORMAT:
            raise ValueError(f"not a {FORMAT} file")
        return QuantizedMLP(
            in_bits=data["in_bits"],
            layers=tuple(
                Layer(
                    weights=np.array(d["weights"], dtype=np.int64),
                    bias=np.array(d["bias"], dtype=np.int64),
                    weight_bits=d["weight_bits"],
                    shift=d["shift"],
                    out_bits=d["out_bits"],
                )
                for d in data["layers"]
            ),
        )
