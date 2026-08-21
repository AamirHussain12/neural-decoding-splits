"""Train the same model under three split protocols and report all three.

The only thing that changes between protocols is which epochs are allowed to be in
the training set. Model, hyperparameters, preprocessing and number of gradient steps
are identical everywhere, so any difference in the reported accuracy is a property
of the split and not of the method.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from model import NeuralTransformer   # noqa: E402

# Fixed once on the tuning subject, then never touched. See PROTOCOL.md.
HP = dict(patch_len=32, d_model=64, n_heads=4, n_layers=2, d_ff=128, dropout=0.3,
          lr=1e-3, weight_decay=0.05, batch_size=32, n_epochs=40)
SEED = 20260821


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)


def standardise(train_x, *others):
    """Per-channel z-scoring with statistics taken from the training epochs only."""
    mean = train_x.mean(axis=(0, 2), keepdims=True)
    std = train_x.std(axis=(0, 2), keepdims=True) + 1e-7
    return [(a - mean) / std for a in (train_x, *others)]


def train_transformer(xtr, ytr, xte, yte, seed=SEED, return_attn=False):
    set_seed(seed)
    n_ch, n_t = xtr.shape[1], xtr.shape[2]
    model = NeuralTransformer(n_ch, n_t, patch_len=HP["patch_len"], d_model=HP["d_model"],
                              n_heads=HP["n_heads"], n_layers=HP["n_layers"],
                              d_ff=HP["d_ff"], dropout=HP["dropout"])
    opt = torch.optim.AdamW(model.parameters(), lr=HP["lr"],
                            weight_decay=HP["weight_decay"])
    loss_fn = nn.CrossEntropyLoss()
    loader = DataLoader(
        TensorDataset(torch.from_numpy(xtr), torch.from_numpy(ytr)),
        batch_size=HP["batch_size"], shuffle=True, drop_last=False,
    )
    model.train()
    for _ in range(HP["n_epochs"]):
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

    model.eval()
    with torch.no_grad():
        xt = torch.from_numpy(xte)
        if return_attn:
            logits, attn = model(xt, return_attn=True)
        else:
            logits, attn = model(xt), None
        pred = logits.argmax(1).numpy()
        # training accuracy from the same fitted model, to show the fit explicitly
        train_pred = model(torch.from_numpy(xtr)).argmax(1).numpy()
    out = {"pred": pred, "train_pred": train_pred, "n_params": model.n_params()}
    if return_attn:
        # mean attention paid to each time patch, averaged over queries and epochs
        out["attn"] = attn.mean(dim=1).numpy()
    return out


def train_csp_lda(xtr, ytr, xte, yte):
    from mne.decoding import CSP
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.pipeline import Pipeline

    n_comp = min(6, xtr.shape[1] - 1)
    pipe = Pipeline([("csp", CSP(n_components=n_comp, log=True, norm_trace=False)),
                     ("lda", LinearDiscriminantAnalysis())])
    pipe.fit(xtr.astype(np.float64), ytr)
    return pipe.predict(xte.astype(np.float64))


def scores(y_true, y_pred):
    from sklearn.metrics import accuracy_score, balanced_accuracy_score
    return dict(accuracy=float(accuracy_score(y_true, y_pred)),
                balanced_accuracy=float(balanced_accuracy_score(y_true, y_pred)),
                n_test=int(len(y_true)))


# ----------------------------------------------------------------------------- splits

def folds_random_epoch(meta, n_repeats=5, seed=SEED):
    """The split almost every quick benchmark uses: shuffle the epochs, cut 80/20.

    Epochs from one run of one subject land on both sides of the cut, which is the
    leak being measured.
    """
    from sklearn.model_selection import StratifiedShuffleSplit
    y = meta["y"]
    splitter = StratifiedShuffleSplit(n_splits=n_repeats, test_size=0.2,
                                      random_state=seed)
    for i, (tr, te) in enumerate(splitter.split(np.zeros_like(y), y)):
        yield f"repeat{i}", tr, te


def folds_within_subject_block(meta):
    """Per subject: train on the first two recording runs, test on the third."""
    subject, run = meta["subject"], meta["run"]
    for s in np.unique(subject):
        tr = np.where((subject == s) & np.isin(run, [3, 7]))[0]
        te = np.where((subject == s) & (run == 11))[0]
        if len(tr) and len(te):
            yield f"subject{s}", tr, te


def folds_across_subject(meta):
    """Leave one subject out. No epoch from the test subject is ever seen."""
    subject = meta["subject"]
    for s in np.unique(subject):
        tr = np.where(subject != s)[0]
        te = np.where(subject == s)[0]
        yield f"heldout_subject{s}", tr, te


def folds_random_epoch_small(meta, n_repeats=5, seed=SEED + 1):
    """`random_epoch`, but the training set is cut to the size of a block fold.

    Added after the tuning subject showed that `within_subject_block` trains on ~30
    epochs while `across_subject` trains on ~360. Without this control, a difference
    between those two protocols could be a difference in how much data they get
    rather than in what the split allows. Here the leak is present and the training
    set is small, so it pairs with `within_subject_block`.
    """
    from sklearn.model_selection import StratifiedShuffleSplit
    y = meta["y"]
    n_train = int(np.median([len(tr) for _, tr, _ in folds_within_subject_block(meta)]))
    rng = np.random.default_rng(seed)
    splitter = StratifiedShuffleSplit(n_splits=n_repeats, test_size=0.2,
                                      random_state=seed)
    for i, (tr, te) in enumerate(splitter.split(np.zeros_like(y), y)):
        # subsample the training pool, keeping the classes balanced
        by_class = [tr[y[tr] == c] for c in (0, 1)]
        per_class = max(1, n_train // 2)
        picked = np.concatenate([rng.choice(idx, size=min(per_class, len(idx)),
                                            replace=False) for idx in by_class])
        yield f"repeat{i}", np.sort(picked), te


PROTOCOLS = {
    "random_epoch": folds_random_epoch,
    "across_subject": folds_across_subject,
    "within_subject_block": folds_within_subject_block,
    "random_epoch_small": folds_random_epoch_small,
}


def run(data_path: pathlib.Path, out_path: pathlib.Path, tune_subject: int,
        skip_baseline: bool = False):
    blob = np.load(data_path, allow_pickle=True)
    keep = blob["subject"] != tune_subject
    X, y = blob["X"][keep], blob["y"][keep]
    meta = {"y": y, "subject": blob["subject"][keep], "run": blob["run"][keep]}

    print(f"reporting on subjects {sorted(set(meta['subject'].tolist()))} "
          f"(subject {tune_subject} held out for tuning and never reported)")
    print(f"X={X.shape}  class balance={np.bincount(y, minlength=2)}\n")

    results = {"data": {"n_epochs": int(len(y)), "n_channels": int(X.shape[1]),
                        "n_times": int(X.shape[2]), "sfreq": float(blob["sfreq"]),
                        "channels": [str(c) for c in blob["channels"]],
                        "tune_subject": tune_subject,
                        "subjects": sorted(int(s) for s in set(meta["subject"].tolist()))},
               "hyperparameters": HP, "seed": SEED, "protocols": {}}

    attn_store = {}
    for name, fold_fn in PROTOCOLS.items():
        print(f"=== {name} ===")
        per_fold = []
        for fold_name, tr, te in fold_fn(meta):
            xtr, xte = standardise(X[tr], X[te])
            ytr, yte = y[tr], y[te]
            want_attn = name == "within_subject_block"
            tf = train_transformer(xtr, ytr, xte, yte, return_attn=want_attn)
            row = {"fold": fold_name, "n_train": int(len(tr)),
                   "transformer": scores(yte, tf["pred"]),
                   "transformer_train_accuracy": scores(ytr, tf["train_pred"])["accuracy"]}
            if want_attn:
                attn_store[fold_name] = tf["attn"].mean(axis=0).tolist()
            if not skip_baseline:
                row["csp_lda"] = scores(yte, train_csp_lda(xtr, ytr, xte, yte))
            per_fold.append(row)
            base = f"  csp_lda {row['csp_lda']['accuracy']:.3f}" if not skip_baseline else ""
            print(f"  {fold_name:<22} n_train={len(tr):<5} "
                  f"transformer {row['transformer']['accuracy']:.3f}{base}")

        summary = {}
        for method in ("transformer", "csp_lda"):
            vals = [f[method]["accuracy"] for f in per_fold if method in f]
            if vals:
                summary[method] = {"mean_accuracy": float(np.mean(vals)),
                                   "sd_accuracy": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                                   "n_folds": len(vals)}
        results["protocols"][name] = {"folds": per_fold, "summary": summary}
        for method, s in summary.items():
            print(f"  -> {method}: {s['mean_accuracy']:.3f} "
                  f"(sd {s['sd_accuracy']:.3f}, {s['n_folds']} folds)")
        print()

    results["attention_within_subject_block"] = attn_store
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"wrote {out_path}")
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=pathlib.Path, default=pathlib.Path("data/epochs.npz"))
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("results/results.json"))
    ap.add_argument("--tune-subject", type=int, default=1)
    ap.add_argument("--skip-baseline", action="store_true")
    args = ap.parse_args()
    run(args.data, args.out, args.tune_subject, args.skip_baseline)
