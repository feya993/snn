import numpy as np

from al_snn import ttfs_encode


def test_ttfs_encode_spikes_earlier_for_larger_values():
    spikes = ttfs_encode(np.array([1.0, 0.5, 0.0]), timesteps=5)
    assert spikes[:, 0].argmax() == 0
    assert spikes[:, 1].argmax() == 2
    assert spikes[:, 2].sum() == 0

