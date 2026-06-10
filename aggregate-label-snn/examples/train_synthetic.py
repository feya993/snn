from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from al_snn import AggregateLabelSNN, ttfs_encode_batch


def make_bars(samples_per_class: int = 40, size: int = 8, seed: int = 1) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    images = []
    labels = []
    for label in (0, 1):
        for _ in range(samples_per_class):
            image = rng.normal(0.08, 0.03, size=(size, size)).astype(np.float32)
            if label == 0:
                image[:, size // 2 - 1 : size // 2 + 1] += 0.9
            else:
                image[size // 2 - 1 : size // 2 + 1, :] += 0.9
            images.append(np.clip(image, 0.0, 1.0).reshape(-1))
            labels.append(label)
    return np.stack(images), np.array(labels, dtype=np.int64)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--timesteps", type=int, default=24)
    parser.add_argument("--hidden", type=int, default=32)
    args = parser.parse_args()

    x, y = make_bars()
    spikes = ttfs_encode_batch(x, timesteps=args.timesteps, threshold=0.12)
    model = AggregateLabelSNN(
        input_size=x.shape[1],
        hidden_size=args.hidden,
        num_classes=2,
        outputs_per_class=4,
        timesteps=args.timesteps,
        target_count=3,
        theta_hidden=0.45,
        theta_output=1.0,
        lr_hidden=0.001,
        lr_output=0.001,
        seed=3,
    )

    for epoch in range(1, args.epochs + 1):
        train_acc = model.train_epoch(spikes, y)
        eval_acc = model.score(spikes, y)
        print(f"epoch={epoch:02d} online_acc={train_acc:.3f} eval_acc={eval_acc:.3f}")


if __name__ == "__main__":
    main()

