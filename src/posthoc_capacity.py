"""Post-hoc, and labelled as such: was the pre-registered failure about capacity?

The registered model memorised its training set and generalised at chance. Two
explanations are cheap to separate. Either the model is too large for 720 training
epochs, in which case a smaller one should do better, or the tokenisation is wrong for
this signal, in which case longer time patches should do better. This script tests
both on the leave-one-subject-out protocol.

Nothing here changes the pre-registered result in results/results.json. It runs on the
same reported subjects, so it is exploration and cannot be read as confirmation.
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import run_experiment as rx   # noqa: E402

# (d_model, n_layers, patch_len). The third row is the pre-registered configuration.
CONFIGS = [
    (16, 1, 32),
    (32, 1, 32),
    (64, 2, 32),
    (32, 1, 64),
    (32, 1, 128),
]
N_FOLDS = 6          # first six held-out subjects, to keep this affordable


def main(data_path=pathlib.Path("data/epochs.npz"),
         out_path=pathlib.Path("results/posthoc_capacity.json")):
    blob = np.load(data_path, allow_pickle=True)
    keep = blob["subject"] != 1
    X, y = blob["X"][keep], blob["y"][keep]
    meta = {"y": y, "subject": blob["subject"][keep], "run": blob["run"][keep]}
    folds = list(rx.folds_across_subject(meta))[:N_FOLDS]

    rows = []
    for d_model, n_layers, patch_len in CONFIGS:
        rx.HP.update(d_model=d_model, n_layers=n_layers, patch_len=patch_len,
                     n_heads=min(4, d_model // 8), n_epochs=40)
        accs = []
        train_accs = []
        for name, tr, te in folds:
            xtr, xte = rx.standardise(X[tr], X[te])
            out = rx.train_transformer(xtr, y[tr], xte, y[te])
            accs.append(rx.scores(y[te], out["pred"])["accuracy"])
            train_accs.append(rx.scores(y[tr], out["train_pred"])["accuracy"])
        row = dict(d_model=d_model, n_layers=n_layers, patch_len=patch_len,
                   n_tokens=X.shape[2] // patch_len,
                   mean_accuracy=float(np.mean(accs)),
                   sd_accuracy=float(np.std(accs, ddof=1)),
                   mean_train_accuracy=float(np.mean(train_accs)),
                   n_folds=len(accs))
        rows.append(row)
        print(f"d_model={d_model:<3} layers={n_layers} patch={patch_len:<4} "
              f"tokens={row['n_tokens']:<3} "
              f"test {row['mean_accuracy']:.3f} ± {row['sd_accuracy']:.3f}  "
              f"train {row['mean_train_accuracy']:.3f}", flush=True)

    out_path.write_text(json.dumps({"folds_used": [f[0] for f in folds],
                                    "protocol": "across_subject",
                                    "results": rows}, indent=2))
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
