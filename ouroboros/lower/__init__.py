"""Lowerings from the golden model's formats to hardware IR (CIRCT core dialects in xDSL)."""

from ouroboros.lower.csd import csd
from ouroboros.lower.parallel import lower_parallel, neuron_module_name, port_widths

__all__ = ["csd", "lower_parallel", "neuron_module_name", "port_widths"]
