"""Command-line entry point for graph-metamer experiments."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from evaluation import MetricTracker, evaluate_run, print_summary
from experiment import MODEL_NAMES, build_model, get_target, load_dataset, set_seed, train_base_model
from generators import feature_density, train_generators


PROJECT_DIR = Path(__file__).resolve().parent
DATASET_NAMES = ("Cora", "CiteSeer", "PubMed", "Squirrel", "Chameleon")


def get_command_line_parser():
    parser = argparse.ArgumentParser(
        description="Train a graph model and generate graph metamers"
    )
    parser.add_argument(
        "--dataset_name", default="CiteSeer", choices=DATASET_NAMES
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_runs", type=int, default=5)
    parser.add_argument("--model_type", default="ChebNet", choices=MODEL_NAMES)
    parser.add_argument(
        "--target_layer", "--key", dest="target_layer", type=int, default=1, choices=(1, 2)
    )
    parser.add_argument(
        "--gen_mode", default="feat", choices=("adj", "feat", "both")
    )
    parser.add_argument(
        "--feat_gen_type",
        default="dis",
        choices=("con", "dis"),
        help="Feature generator: continuous or discrete",
    )
    parser.add_argument("--hidden_channels", type=int, default=32)

    parser.add_argument("--lr_model", type=float, default=1e-3)
    parser.add_argument("--wd_model", type=float, default=5e-4)
    parser.add_argument("--lr_gen", type=float, default=5e-4)
    parser.add_argument("--num_epochs_model", type=int, default=10000)
    parser.add_argument("--num_epochs_gen", type=int, default=10000)
    parser.add_argument(
        "--patience1", type=int, default=5000, help="Generator early-stop patience"
    )
    parser.add_argument(
        "--patience2", type=int, default=100, help="Base-model early-stop patience"
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Legacy compatibility option; top-k generators infer their own threshold",
    )
    parser.add_argument(
        "--m2m_num_chunks", type=int, default=2, help="Number of M2MGNN chunks"
    )
    parser.add_argument(
        "--m2m_lam", type=float, default=1.0, help="Weight of the M2MGNN regularizer"
    )
    return parser


def make_model(args, dataset):
    return build_model(
        args.model_type,
        dataset.num_node_features,
        args.hidden_channels,
        dataset.num_classes,
        args.m2m_num_chunks,
    )


def run_experiment(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(args.seed)
    dataset, data = load_dataset(args.dataset_name, PROJECT_DIR / "data", device)
    feature_mean = data.x.mean(dim=0, keepdim=True)
    feature_std = data.x.std(dim=0, keepdim=True)
    print(f"device = {device}")
    print(f"feature density = {feature_density(data.x):.6f}")
    print(f"feature min/max = {float(data.x.min())}/{float(data.x.max())}")

    tracker = MetricTracker()
    for run in range(args.num_runs):
        print(f"\n===== Run {run + 1}/{args.num_runs} =====")
        set_seed(args.seed + run)

        artifact_dir = PROJECT_DIR / "checkpoints" / args.dataset_name / args.model_type
        artifact_dir.mkdir(parents=True, exist_ok=True)
        tag = (
            f"ds={args.dataset_name}_model={args.model_type}_h={args.hidden_channels}"
            f"_featgen={args.feat_gen_type}_run={run}"
        )
        checkpoint_path = artifact_dir / f"{tag}_base.pth"

        base_model = make_model(args, dataset).to(device)
        train_base_model(base_model, data, args, checkpoint_path)

        fixed_model = make_model(args, dataset).to(device)
        fixed_model.load_state_dict(
            torch.load(checkpoint_path, map_location=device, weights_only=True)
        )
        fixed_model.eval()
        for parameter in fixed_model.parameters():
            parameter.requires_grad_(False)
        with torch.no_grad():
            target = get_target(
                fixed_model,
                data.x,
                data.edge_index,
                None,
                args.target_layer,
            )

        training_result = train_generators(
            args,
            fixed_model,
            data,
            target,
            dataset.num_node_features,
            feature_mean,
            feature_std,
        )
        print(
            f"Run {run} minimum representation loss="
            f"{training_result.minimum_representation_loss:.4f}"
        )
        evaluate_run(
            args,
            fixed_model,
            data,
            target,
            training_result,
            tracker,
            artifact_dir,
            tag,
        )

    print_summary(tracker)


def main():
    args = get_command_line_parser().parse_args()
    if args.num_runs < 1:
        raise ValueError("--num_runs must be at least 1")
    run_experiment(args)


if __name__ == "__main__":
    main()
