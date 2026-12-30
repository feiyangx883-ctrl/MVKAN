"""Entry point for MV-KAN experiments."""

import os

# Must be set before CUDA is initialized for deterministic cuBLAS operations.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from molgraph.dataset import (
    generateDatasetSplitting,
    generateGraphDataset,
    generateVocabTrain,
    getDataset,
    getPosWeight,
)
from molgraph.experiment import ArgumentParser
from molgraph.training import Trainer


def main():
    parser = ArgumentParser()
    args = parser.getArgument()
    print(args)

    datasets = getDataset(args.file, args.smiles, args.task, args.splitting)
    if args.graphtask in ["classification", "multitask"]:
        args.pos_weight = getPosWeight(datasets)
        print("pos_weight:", args.pos_weight)

    generateDatasetSplitting(
        args.file, args.splitting, args.fold, args.splitting_seed
    )
    generateGraphDataset(args.file)

    if "substructure" in args.reduced:
        os.makedirs("vocab", exist_ok=True)
        generateVocabTrain(
            args.file,
            args.splitting_seed,
            args.fold,
            vocab_len=args.vocab_len,
        )

    trainer = Trainer(args)
    trainer.train()
    print("COMPLETED!")


if __name__ == "__main__":
    main()
