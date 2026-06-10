# Aggregate-Label SNN Reproduction

This repository is a compact Python reproduction of the learning rule in:

> Guanyu Chen et al., "An Edge Neuromorphic Processor With High-Accuracy On-Chip Aggregate-Label Learning", IEEE TCAS-II, 2025.

The paper reports an FPGA implementation of a two-layer fully connected spiking neural network trained with a hardware-friendly aggregate-label (AL) rule and direct feedback alignment (DFA). The original paper points to the authors' reference data/code at `https://github.com/CQU-cgy/AggregateLabel`; this project provides an independent, readable NumPy implementation of the algorithmic core.

## What Is Implemented

- Time-to-first-spike (TTFS) input encoding.
- Two-layer fully connected integrate-and-fire SNN.
- Threshold-increment firing behavior from Eq. (1)-(3).
- Output aggregate-label loss/error from Eq. (4)-(5).
- Hidden-layer DFA error projection from Eq. (7).
- Weight updates using presynaptic spike counts up to each neuron's peak time from Eq. (10).
- Paper-style grouped output decoding, where multiple output neurons may be assigned to each class.
- Lightweight hardware mapping helpers for the paper's uniform neuron-core mapping idea.

## Scope

This is an algorithm reproduction, not an FPGA RTL reproduction. The defaults are intentionally small so tests and examples run quickly on a laptop. The paper's FPGA evaluation used up to `784-512-100`, `T=64`, TTFS inputs, ten output neurons per class, and target spike count `3`.

## Install

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

The core package only requires NumPy.

## Quick Run

Train on a deterministic synthetic bars dataset:

```powershell
python examples/train_synthetic.py --epochs 8
```

Run tests:

```powershell
pytest
```

## Minimal Usage

```python
from al_snn import AggregateLabelSNN, ttfs_encode

model = AggregateLabelSNN(
    input_size=28 * 28,
    hidden_size=512,
    num_classes=10,
    outputs_per_class=10,
    timesteps=64,
    target_count=3,
    seed=7,
)

spikes = ttfs_encode(image.reshape(-1), timesteps=64)
prediction = model.predict_one(spikes)
model.train_one(spikes, label=3)
```

## Notes For Paper Reproduction

The paper's reported software simulation uses a `784-800-10` FC-SNN and reports `97.04%` on MNIST. The FPGA prototype uses `784-512-100`, `T=64`, ten output neurons per class, and classifies by the class whose output-neuron average spike count is closest to `3`.

To reproduce MNIST-like experiments, prepare images as flattened values in `[0, 1]`, encode them with TTFS, then train with `AggregateLabelSNN`. Dataset download helpers are intentionally omitted so the repository remains small and offline-friendly.

