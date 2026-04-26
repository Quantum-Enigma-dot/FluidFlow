from __future__ import annotations

import argparse

from app.ml.train import run_training_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train fluid-flow ML models and export artifacts."
    )
    parser.add_argument("--samples", type=int, default=3000, help="Number of synthetic samples")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="Optional path to existing dataset CSV",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_training_pipeline(
        dataset_path=args.dataset,
        n_samples=args.samples,
        random_state=args.seed,
        save_artifacts_to_disk=True,
    )

    evaluation = result["evaluation"]

    print("Training complete")
    print(f"Best model: {result['best_model_name']}")
    print(f"Dataset size: {len(result['dataset'])}")
    print(f"Test accuracy: {evaluation.accuracy:.4f}")
    print(f"Model artifact: {result['model_path']}")
    print(f"Metadata artifact: {result['metadata_path']}")


if __name__ == "__main__":
    main()
