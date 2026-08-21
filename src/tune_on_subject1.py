"""Fix the hyperparameters on subject 1, whose data is then never reported.

Everything the model needs decided in advance gets decided here, once. The output of
this script is a number of training passes and a confirmation that the architecture
can learn the task at all on one person's data.
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import run_experiment as rx   # noqa: E402

TUNE_SUBJECT = 1
CANDIDATE_PASSES = [10, 20, 40, 60, 80]


def main(data_path=pathlib.Path("data/epochs.npz")):
    blob = np.load(data_path, allow_pickle=True)
    m = blob["subject"] == TUNE_SUBJECT
    X, y, run = blob["X"][m], blob["y"][m], blob["run"][m]
    tr = np.isin(run, [3, 7])
    te = run == 11
    xtr, xte = rx.standardise(X[tr], X[te])
    ytr, yte = y[tr], y[te]
    print(f"subject {TUNE_SUBJECT}: train {tr.sum()} epochs, test {te.sum()} epochs, "
          f"channels {X.shape[1]}, samples {X.shape[2]}")

    rows = []
    for n in CANDIDATE_PASSES:
        rx.HP["n_epochs"] = n
        out = rx.train_transformer(xtr, ytr, xte, yte)
        train_out = rx.train_transformer(xtr, ytr, xtr, ytr)   # fit quality, same seed
        acc = rx.scores(yte, out["pred"])["accuracy"]
        tracc = rx.scores(ytr, train_out["pred"])["accuracy"]
        rows.append((n, tracc, acc))
        print(f"  passes={n:<3} train acc {tracc:.3f}  subject-1 test acc {acc:.3f}")

    print(f"\nmodel parameters: {out['n_params']:,}")
    print("\nchoose the smallest number of passes after which subject-1 test accuracy "
          "stops improving; that value goes into HP and is not revisited.")
    return rows


if __name__ == "__main__":
    main()
