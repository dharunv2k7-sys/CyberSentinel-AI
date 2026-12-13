"""CLI runner to simulate network flows, train CyberSentinel AI models, and print evaluation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from cybersentinel.pipeline import CyberSentinelPipeline


def main() -> None:
    print("Training CyberSentinel AI (LightGBM + PyTorch MLP + Deep Autoencoder/IsoForest)...")
    pipeline = CyberSentinelPipeline.train_and_evaluate(save_artifacts=True)
    print("\n=== CyberSentinel Evaluation Summary ===")
    print(json.dumps(pipeline.metrics_report["models"], indent=2))
    print("\n=== Zero-Day Unseen Attack Benchmark ===")
    print(json.dumps(pipeline.metrics_report["zero_day_benchmark"], indent=2))
    print("\nArtifacts saved to ./artifacts and datasets saved to ./data")


if __name__ == "__main__":
    main()
