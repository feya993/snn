from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CoreMapping:
    core_count: int
    neurons_per_core: int
    layer_neurons: int

    def core_for_neuron(self, neuron_index: int) -> int:
        if neuron_index < 0 or neuron_index >= self.layer_neurons:
            raise IndexError("neuron_index out of range")
        return neuron_index // self.neurons_per_core

    def local_index(self, neuron_index: int) -> int:
        if neuron_index < 0 or neuron_index >= self.layer_neurons:
            raise IndexError("neuron_index out of range")
        return neuron_index % self.neurons_per_core


def uniform_core_mapping(layer_neurons: int, core_count: int) -> CoreMapping:
    """Map neurons uniformly across cores, as in the paper's layer-wise mapping."""

    if layer_neurons <= 0:
        raise ValueError("layer_neurons must be positive")
    if core_count <= 0:
        raise ValueError("core_count must be positive")
    neurons_per_core = (layer_neurons + core_count - 1) // core_count
    return CoreMapping(core_count=core_count, neurons_per_core=neurons_per_core, layer_neurons=layer_neurons)

