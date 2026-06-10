from al_snn import uniform_core_mapping


def test_uniform_core_mapping_indexes_neurons():
    mapping = uniform_core_mapping(layer_neurons=10, core_count=4)
    assert mapping.neurons_per_core == 3
    assert mapping.core_for_neuron(8) == 2
    assert mapping.local_index(8) == 2

