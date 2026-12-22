"""Lowerings from the golden model's formats to hardware IR (CIRCT core dialects in xDSL)."""

from ouroboros.lower.csd import csd
from ouroboros.lower.layer import Adders, Hierarchy, neuron_module_name, shared_module_name
from ouroboros.lower.parallel import lower_parallel, port_widths
from ouroboros.lower.serial import SerialTiming, lower_serial, serial_timing
from ouroboros.lower.sharing import SharedLayer, share, unshared
from ouroboros.lower.triples import Goal

__all__ = [
    "Adders",
    "Goal",
    "Hierarchy",
    "SerialTiming",
    "SharedLayer",
    "csd",
    "lower_parallel",
    "lower_serial",
    "neuron_module_name",
    "port_widths",
    "serial_timing",
    "share",
    "shared_module_name",
    "unshared",
]
