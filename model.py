from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from evaluation import evaluate
from features import TAGS, embeddings, load_data, Problem
from fusion import (
    fit_preprocessing,
    load_model,
    model_inputs,
    probabilities,
    save_model,
    thresholds,
    train_network,
    validation_split,
)


def write_predictions(path : Path, problems : list[Problem], scores, cutoffs) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        for i, (row, values) in enumerate(zip(problems, scores)):
            selected = [tag for tag, passed in zip(TAGS, values >= cutoffs) if passed]
            item = {
                "row": i,
                "filename": row.filename,
                "fusion": {
                    "tags": selected,
                    "scores": dict(zip(TAGS, values.tolist())),
                },
            }
            file.write(json.dumps(item, ensure_ascii=False) + "\n")
            print(f"Predicted tags {selected} for problem {str(row.filename)}")


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data", type=Path, required=True, help="Directory with one problem per .json file.")
    common.add_argument("--cache", type=Path, help="Embedding directory. Defaults to DATA/embeddings.")
    common.add_argument("--device", default="cpu", help="Device for the Transformer encoders.")
    common.add_argument("--batch", type=int, default=8, help="Maximum encoder windows per forward pass.")
    common.add_argument("--jobs", type=int, default=4, help="CPU threads.")

    commands = cli.add_subparsers(dest="command", required=True)
    commands.add_parser("embed", parents=[common], help="Compute or load the two embedding arrays.")
    train_cmd = commands.add_parser("train", parents=[common], help="Train and save the fusion model.")
    eval_cmd = commands.add_parser("evaluate", parents=[common], help="Evaluate on stratified folds.")
    pred_cmd = commands.add_parser("predict", parents=[common], help="Predict tags for new problems.")

    for cmd in (train_cmd, eval_cmd, pred_cmd):
        cmd.add_argument("--out", type=Path, required=True, help="New output directory or prediction file.")
    for cmd in (train_cmd, eval_cmd):
        cmd.add_argument("--epochs", type=int, default=12)

    train_cmd.add_argument("--seed", type=int, default=42)
    eval_cmd.add_argument("--folds", type=int, default=5)
    eval_cmd.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    eval_cmd.add_argument("--tfidf-only", action="store_true", help="Train and score the head on TF-IDF alone.")
    pred_cmd.add_argument("--model", type=Path, default=Path("model"))
    args = cli.parse_args(argv)

    if (
        hasattr(args, "out")
        and args.out.exists()
        and (args.command == "predict" or not args.out.is_dir() or any(args.out.iterdir()))
    ):
        cli.error(f"Choose a new output path. {args.out} already exists.")

    torch.set_num_threads(args.jobs)
    labeled = args.command in ("train", "evaluate")
    problems = load_data(args.data, labeled=labeled)

    if args.command == "predict":
        net, prep, cutoffs, config = load_model(args.model)

    vectors = None
    if not getattr(args, "tfidf_only", False):
        vectors = embeddings(
            problems,
            args.cache or args.data / "embeddings",
            device=args.device,
            batch=args.batch,
        )

    if args.command == "embed":
        shapes = [tuple(vector.shape) for vector in vectors]
        print(f"{len(problems)} problems. Statement and code embedding shapes are {shapes}.")
        return

    if args.command == "predict":
        inputs = model_inputs(problems, vectors, *prep)
        scores = probabilities(net, inputs, np.arange(len(problems)))
        write_predictions(args.out, problems, scores, cutoffs)
        print(f"Wrote {len(problems)} predictions to {args.out}")
        return

    y = np.asarray([problem.target for problem in problems], dtype=np.int8)

    if args.command == "evaluate":
        args.out.mkdir(parents=True, exist_ok=True)
        evaluate(problems, vectors, y, args.out, seeds=args.seeds, folds=args.folds, epochs=args.epochs)
        return

    train, val = validation_split(y, args.seed)

    prep = fit_preprocessing(problems, y, train)
    inputs = model_inputs(problems, vectors, *prep)
    net = train_network(inputs, y, train, args.seed, args.epochs, log_dir=args.out / "tensorboard", val=val)

    cutoffs = thresholds(y[val], probabilities(net, inputs, val))

    save_model(
        args.out, net, prep, inputs, cutoffs,
        train_size=len(train), seed=args.seed,
    )
    print(f"Saved fusion model trained on {len(train)} problems to {args.out}")


if __name__ == "__main__":
    main()
