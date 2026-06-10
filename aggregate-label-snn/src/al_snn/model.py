from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ForwardState:
    hidden_spikes: np.ndarray
    output_spikes: np.ndarray
    hidden_counts: np.ndarray
    output_counts: np.ndarray
    hidden_peak: np.ndarray
    output_peak: np.ndarray
    hidden_peak_time: np.ndarray
    output_peak_time: np.ndarray


class AggregateLabelSNN:
    """Two-layer IF SNN trained by aggregate-label learning with DFA."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_classes: int,
        outputs_per_class: int = 1,
        timesteps: int = 64,
        target_count: int = 3,
        theta_hidden: float = 1.0,
        theta_output: float = 1.0,
        lr_hidden: float = 0.002,
        lr_output: float = 0.002,
        weight_scale: float = 0.05,
        seed: int | None = None,
    ) -> None:
        if min(input_size, hidden_size, num_classes, outputs_per_class, timesteps, target_count) <= 0:
            raise ValueError("network dimensions, timesteps, and target_count must be positive")

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes
        self.outputs_per_class = outputs_per_class
        self.output_size = num_classes * outputs_per_class
        self.timesteps = timesteps
        self.target_count = target_count
        self.theta_hidden = float(theta_hidden)
        self.theta_output = float(theta_output)
        self.lr_hidden = float(lr_hidden)
        self.lr_output = float(lr_output)
        self.rng = np.random.default_rng(seed)

        self.w1 = self.rng.normal(0.0, weight_scale, size=(hidden_size, input_size)).astype(np.float32)
        self.w2 = self.rng.normal(0.0, weight_scale, size=(self.output_size, hidden_size)).astype(np.float32)
        self.feedback = self.rng.choice([-1.0, 1.0], size=(hidden_size, self.output_size)).astype(np.float32)

    def desired_counts(self, label: int) -> np.ndarray:
        if label < 0 or label >= self.num_classes:
            raise ValueError("label out of range")
        desired = np.zeros(self.output_size, dtype=np.float32)
        start = label * self.outputs_per_class
        desired[start : start + self.outputs_per_class] = self.target_count
        return desired

    def forward(self, input_spikes: np.ndarray) -> ForwardState:
        spikes = self._validate_spikes(input_spikes, self.input_size)

        hidden_v = np.zeros(self.hidden_size, dtype=np.float32)
        output_v = np.zeros(self.output_size, dtype=np.float32)
        hidden_q = np.zeros(self.hidden_size, dtype=np.int16)
        output_q = np.zeros(self.output_size, dtype=np.int16)
        hidden_peak = np.full(self.hidden_size, -np.inf, dtype=np.float32)
        output_peak = np.full(self.output_size, -np.inf, dtype=np.float32)
        hidden_peak_time = np.zeros(self.hidden_size, dtype=np.int64)
        output_peak_time = np.zeros(self.output_size, dtype=np.int64)
        hidden_spikes = np.zeros((self.timesteps, self.hidden_size), dtype=np.uint8)
        output_spikes = np.zeros((self.timesteps, self.output_size), dtype=np.uint8)

        for t in range(self.timesteps):
            hidden_v += self.w1 @ spikes[t].astype(np.float32)
            self._update_peaks(hidden_v, hidden_peak, hidden_peak_time, t)
            hidden_fire = hidden_v >= (hidden_q + 1) * self.theta_hidden
            hidden_spikes[t, hidden_fire] = 1
            hidden_q += hidden_fire.astype(np.int16)

            output_v += self.w2 @ hidden_spikes[t].astype(np.float32)
            self._update_peaks(output_v, output_peak, output_peak_time, t)
            output_fire = output_v >= (output_q + 1) * self.theta_output
            output_spikes[t, output_fire] = 1
            output_q += output_fire.astype(np.int16)

        return ForwardState(
            hidden_spikes=hidden_spikes,
            output_spikes=output_spikes,
            hidden_counts=hidden_q,
            output_counts=output_q,
            hidden_peak=hidden_peak,
            output_peak=output_peak,
            hidden_peak_time=hidden_peak_time,
            output_peak_time=output_peak_time,
        )

    def train_one(self, input_spikes: np.ndarray, label: int) -> tuple[int, ForwardState]:
        spikes = self._validate_spikes(input_spikes, self.input_size)
        state = self.forward(spikes)
        desired = self.desired_counts(label)

        e2 = np.zeros(self.output_size, dtype=np.float32)
        under = state.output_counts < desired
        over = state.output_counts > desired
        e2[under] = state.output_peak[under] - desired[under] * self.theta_output
        e2[over] = state.output_peak[over] - (desired[over] + 1.0) * self.theta_output
        e1 = (self.feedback @ e2) / max(self.output_size, 1)

        hidden_prefix = self._prefix_counts(state.hidden_spikes)
        input_prefix = self._prefix_counts(spikes)
        self.w2 += self._weight_delta(e2, hidden_prefix, state.output_peak_time, self.lr_output)
        self.w1 += self._weight_delta(e1, input_prefix, state.hidden_peak_time, self.lr_hidden)
        return self.decode(state.output_counts), state

    def train_epoch(self, spike_batch: np.ndarray, labels: np.ndarray, shuffle: bool = True) -> float:
        batch = np.asarray(spike_batch)
        labels = np.asarray(labels, dtype=np.int64)
        if len(batch) != len(labels):
            raise ValueError("spike_batch and labels must have the same length")
        order = np.arange(len(labels))
        if shuffle:
            self.rng.shuffle(order)
        correct = 0
        for idx in order:
            prediction, _ = self.train_one(batch[idx], int(labels[idx]))
            correct += int(prediction == labels[idx])
        return correct / max(len(labels), 1)

    def predict_one(self, input_spikes: np.ndarray) -> int:
        return self.decode(self.forward(input_spikes).output_counts)

    def score(self, spike_batch: np.ndarray, labels: np.ndarray) -> float:
        labels = np.asarray(labels, dtype=np.int64)
        predictions = np.array([self.predict_one(sample) for sample in spike_batch], dtype=np.int64)
        return float(np.mean(predictions == labels))

    def decode(self, output_counts: np.ndarray) -> int:
        counts = np.asarray(output_counts, dtype=np.float32).reshape(self.num_classes, self.outputs_per_class)
        class_means = counts.mean(axis=1)
        return int(np.argmin(np.abs(class_means - self.target_count)))

    def _validate_spikes(self, input_spikes: np.ndarray, expected_size: int) -> np.ndarray:
        spikes = np.asarray(input_spikes, dtype=np.uint8)
        if spikes.shape != (self.timesteps, expected_size):
            raise ValueError(f"expected spikes with shape {(self.timesteps, expected_size)}, got {spikes.shape}")
        return spikes

    @staticmethod
    def _update_peaks(values: np.ndarray, peaks: np.ndarray, peak_times: np.ndarray, t: int) -> None:
        improved = values > peaks
        peaks[improved] = values[improved]
        peak_times[improved] = t

    @staticmethod
    def _prefix_counts(spikes: np.ndarray) -> np.ndarray:
        return np.cumsum(spikes.astype(np.float32), axis=0)

    @staticmethod
    def _weight_delta(errors: np.ndarray, presyn_prefix: np.ndarray, peak_times: np.ndarray, lr: float) -> np.ndarray:
        rows = presyn_prefix[peak_times]
        return (-lr * errors[:, None] * rows).astype(np.float32)

