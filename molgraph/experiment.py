"""Experiment configuration, logging and reproducibility utilities."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

import numpy as np
import pandas as pd
import torch


class ArgumentParser:
    def __init__(self):
        self.parser = argparse.ArgumentParser()

        # Experiment
        self.parser.add_argument("--seed", type=int, default=42)
        self.parser.add_argument("--experiment_number", default="001", type=str)
        self.parser.add_argument(
            "-m", "--model", choices=["GAT", "GIN"], default="GAT"
        )

        # Dataset
        self.parser.add_argument(
            "-f", "--file", default="bace", type=str,
            help="dataset key in dataset/_dataset.csv",
        )
        self.parser.add_argument(
            "--schema",
            default="AR",
            choices=["A", "R", "R_0", "R_N", "AR", "AR_0", "AR_N"],
            type=str,
        )
        self.parser.add_argument(
            "--reduced",
            nargs="*",
            default=["substructure", "functional"],
            choices=[
                "junctiontree",
                "cluster",
                "functional",
                "pharmacophore",
                "substructure",
            ],
            type=str,
        )
        self.parser.add_argument("--fold", default=5, type=int)
        self.parser.add_argument("--vocab_len", default=100, type=int)

        # Model
        self.parser.add_argument("--num_layers", default=3, type=int)
        self.parser.add_argument("--num_layers_self", default=3, type=int)
        self.parser.add_argument("--num_layers_reduced", default=3, type=int)
        self.parser.add_argument("--num_layers_self_reduced", default=3, type=int)
        self.parser.add_argument("--heads", default=2, type=int)
        self.parser.add_argument("--in_channels", type=int, default=256)
        self.parser.add_argument("--hidden_channels", type=int, default=256)
        self.parser.add_argument("--out_channels", type=int, default=256)
        self.parser.add_argument("--edge_dim", type=int, default=32)
        self.parser.add_argument("--mol_embedding", type=int, default=256)

        # Training
        self.parser.add_argument("--batch_size", default=64, type=int)
        self.parser.add_argument("--lr", type=float, default=5e-5)
        self.parser.add_argument("--weight_decay", type=float, default=5e-5)
        self.parser.add_argument("--grad_norm", type=float, default=1.0)
        self.parser.add_argument("--dropout", default=0.3, type=float)
        self.parser.add_argument("--num_epochs", default=300, type=int)
        self.parser.add_argument("--patience", type=int, default=20)
        self.parser.add_argument(
            "--lr_schedule",
            action=argparse.BooleanOptionalAction,
            default=True,
        )
        self.parser.add_argument(
            "--batch_normalize", action="store_true", default=False
        )
        self.parser.add_argument(
            "--gpu", type=int, default=0,
            help="CUDA device index; use -1 for CPU",
        )

        # Fourier-KAN readout (FKR)
        self.parser.add_argument(
            "--use_kan_readout",
            action="store_true",
            default=False,
            help="replace the MLP readout with a Fourier-KAN readout",
        )
        self.parser.add_argument("--kan_grid_size", type=int, default=4)
        self.parser.add_argument(
            "--kan_readout_norm",
            type=str,
            default="none",
            choices=["none", "batchnorm", "layernorm"],
        )
        self.parser.add_argument(
            "--kan_freq_scale", type=float, default=1.0,
            help="frequency scaling factor omega in Eq. (8)",
        )
        self.parser.add_argument(
            "--kan_adaptive_freq",
            action=argparse.BooleanOptionalAction,
            default=False,
            help="learn the harmonic frequencies (extension, off by default)",
        )
        self.parser.add_argument(
            "--kan_input_norm",
            action=argparse.BooleanOptionalAction,
            default=False,
            help="LayerNorm the input before the Fourier basis (extension)",
        )
        self.parser.add_argument(
            "--kan_readout_residual",
            action=argparse.BooleanOptionalAction,
            default=False,
            help="add an input residual to the readout (extension)",
        )

        # Fourier-KAN alignment (FKA) and cross-view fusion
        self.parser.add_argument(
            "--align_mode",
            type=str,
            default="none",
            choices=["none", "linear", "mlp", "fourier"],
            help="none: concatenate view embeddings; fourier: proposed FKA",
        )
        self.parser.add_argument(
            "--align_dim", type=int, default=None,
            help="shared alignment dimension; defaults to --mol_embedding",
        )
        self.parser.add_argument(
            "--use_cross_attention",
            action="store_true",
            default=False,
        )
        self.parser.add_argument("--align_heads", type=int, default=4)
        self.parser.add_argument("--lambda_align", type=float, default=0.0)
        self.parser.add_argument(
            "--align_loss_on",
            type=str,
            default="refined",
            choices=["projected", "refined"],
        )
        self.parser.add_argument("--lambda_kan_reg", type=float, default=0.0)

    def getParser(self):
        return self.parser

    def getArgument(self, arguments=None):
        args = self.parser.parse_args(arguments)

        if args.schema == "A" and args.reduced:
            print("schema A is atom-only; ignoring --reduced")
            args.reduced = []
        if args.schema != "A" and not args.reduced:
            self.parser.error(
                f"schema {args.schema} requires at least one --reduced view"
            )

        if args.align_mode == "none":
            if args.use_cross_attention:
                self.parser.error(
                    "--use_cross_attention requires --align_mode != none"
                )
            if args.lambda_align != 0.0:
                self.parser.error(
                    "--lambda_align requires --align_mode != none"
                )
        else:
            if args.align_dim is None:
                args.align_dim = args.mol_embedding
            if args.align_dim <= 0:
                self.parser.error("--align_dim must be positive")
            if args.use_cross_attention and args.align_dim % args.align_heads != 0:
                self.parser.error(
                    "align_dim must be divisible by align_heads"
                )
        if args.align_dim is None:
            args.align_dim = args.mol_embedding
        if args.lambda_align < 0 or args.lambda_kan_reg < 0:
            self.parser.error("loss weights must be non-negative")
        if args.fold < 1:
            self.parser.error("--fold must be at least 1")

        # Device selection. CUDA_VISIBLE_DEVICES can be used on a multi-GPU host.
        if args.gpu >= 0 and torch.cuda.is_available():
            torch.cuda.set_device(args.gpu)
            args.device = torch.device(f"cuda:{args.gpu}")
        else:
            args.gpu = -1
            args.device = torch.device("cpu")

        set_seed(args.seed)

        dataset_path = os.path.join(".", "dataset", "_dataset.csv")
        if not os.path.exists(dataset_path):
            raise FileNotFoundError(dataset_path)
        dataset_df = pd.read_csv(dataset_path)
        dataset_dict = {
            row["file"]: {
                "smiles": row["smiles"],
                "task": row["task"],
                "splitting": row["splitting"],
                "graphtask": row["graphtask"],
                "class_number": row["class_number"],
            }
            for _, row in dataset_df.iterrows()
        }
        if args.file not in dataset_dict:
            raise KeyError(
                f"Dataset '{args.file}' is not listed in {dataset_path}"
            )
        info = dataset_dict[args.file]
        args.smiles = info["smiles"]
        args.task = info["task"]
        args.splitting = info["splitting"]
        args.splitting_seed = args.seed
        args.graphtask = info["graphtask"]
        args.class_number = info["class_number"]
        args.device = set_device(args)
        return args


class Logger:
    def __init__(self, filepath, mode, lock=None):
        if mode not in ["w", "a"]:
            raise ValueError("mode must be 'w' or 'a'")
        self.filepath = filepath
        self.mode = mode
        self.lock = lock

    def log(self, message):
        if self.lock:
            self.lock.acquire()
        try:
            with open(self.filepath, self.mode, encoding="utf-8") as handle:
                handle.write(str(message) + "\n")
        finally:
            if self.lock:
                self.lock.release()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.set_default_dtype(torch.float32)
    return seed


def set_experiment_name(args, hyper=False):
    timestamp = time.strftime("%Y-%b-%d-%H:%M:%S", time.localtime())
    if isinstance(args.reduced, str):
        reduced_list = args.reduced if args.reduced else "full"
    else:
        reduced_list = (
            "_".join(args.reduced) if len(args.reduced) > 0 else "full"
        )

    model_tag = args.model
    if args.use_kan_readout:
        model_tag += "_KA"
    if args.align_mode != "none":
        model_tag += f"_{args.align_mode.upper()}"
    if args.use_cross_attention:
        model_tag += "_CA"
    if args.lambda_align > 0:
        model_tag += f"_AL{args.lambda_align:g}"

    parts = [args.file, f"{model_tag}_{args.schema}_{reduced_list}"]
    if hyper:
        parts.append("hyper")
    parts.append(timestamp)
    log_folder_name = os.path.join(*parts)

    for subdir in ("checkpoints", "results", "logs"):
        os.makedirs(os.path.join("./dataset", log_folder_name, subdir), exist_ok=True)

    print(f"Experiment directory: dataset/{log_folder_name}")
    args.log_folder_name = log_folder_name
    args.exp_name = str(args.experiment_number)

    config = vars(args).copy()
    config["device"] = str(args.device)
    with open(
        os.path.join("./dataset", log_folder_name, "checkpoints", "config.json"),
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(
            config,
            handle,
            indent=2,
            ensure_ascii=False,
            default=lambda value: value.tolist()
            if isinstance(value, np.ndarray)
            else value.item()
            if isinstance(value, (np.integer, np.floating))
            else str(value),
        )

    return log_folder_name, args.exp_name


def set_logger_fold(log_folder_name, exp_name, seed, fold_number):
    return Logger(
        os.path.join(
            "./dataset",
            log_folder_name,
            "logs",
            f"exp-{exp_name}_seed-{seed}_fold-{fold_number}.log",
        ),
        mode="a",
    )


def set_device(args):
    if args.gpu >= 0 and torch.cuda.is_available():
        torch.cuda.set_device(args.gpu)
        return torch.device(f"cuda:{args.gpu}")
    return torch.device("cpu")


def get_cosine_schedule_with_warmup(
    optimizer, num_warmup_steps, num_training_steps
):
    """Local replacement for transformers' cosine schedule."""
    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(
            max(1, num_training_steps - num_warmup_steps)
        )
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
