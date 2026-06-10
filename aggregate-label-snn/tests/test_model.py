import numpy as np

from al_snn import AggregateLabelSNN, ttfs_encode


def test_forward_shapes_and_counts():
    model = AggregateLabelSNN(4, 3, 2, outputs_per_class=2, timesteps=6, seed=2)
    spikes = ttfs_encode(np.array([1.0, 0.2, 0.0, 0.8]), timesteps=6)
    state = model.forward(spikes)
    assert state.hidden_spikes.shape == (6, 3)
    assert state.output_spikes.shape == (6, 4)
    assert state.output_counts.shape == (4,)


def test_train_one_updates_weights():
    model = AggregateLabelSNN(4, 3, 2, outputs_per_class=1, timesteps=6, seed=2)
    spikes = ttfs_encode(np.array([1.0, 0.2, 0.0, 0.8]), timesteps=6)
    before_w1 = model.w1.copy()
    before_w2 = model.w2.copy()
    prediction, state = model.train_one(spikes, label=1)
    assert prediction in (0, 1)
    assert state.output_counts.shape == (2,)
    assert not np.array_equal(model.w1, before_w1) or not np.array_equal(model.w2, before_w2)

