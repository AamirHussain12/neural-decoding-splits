"""Turn results.json into the table that goes in the README, plus the attention plot."""
from __future__ import annotations

import json
import pathlib

import numpy as np

LABEL = {
    "random_epoch": "Random epoch split, pooled subjects (leaky, n_train 612)",
    "across_subject": "Leave one subject out (clean, n_train 720)",
    "within_subject_block": "One subject, held-out run (clean, n_train 30)",
    "random_epoch_small": "Random split, pooled subjects (leaky, n_train 30)",
}


def table(results: dict) -> str:
    lines = ["| Split protocol | Transformer (test) | Transformer (train) | CSP + LDA (test) | Folds |",
             "|---|---|---|---|---|"]
    for key, label in LABEL.items():
        block = results["protocols"][key]
        summary = block["summary"]
        tf = summary.get("transformer", {})
        cl = summary.get("csp_lda", {})
        tr = np.mean([f["transformer_train_accuracy"] for f in block["folds"]])
        fmt = lambda d: (f"{d['mean_accuracy']:.3f} ± {d['sd_accuracy']:.3f}"
                         if d else "not run")
        lines.append(f"| {label} | {fmt(tf)} | {tr:.3f} | {fmt(cl)} | "
                     f"{tf.get('n_folds', 0)} |")
    return "\n".join(lines)


def attention_figure(results: dict, out_path: pathlib.Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    store = results.get("attention_within_subject_block", {})
    if not store:
        return None
    mats = np.array([np.array(v) for v in store.values()])   # (folds, patches)
    per_patch = mats.mean(axis=0)                            # attention received
    sfreq = results["data"]["sfreq"]
    patch_len = results["hyperparameters"]["patch_len"]
    centres = (np.arange(len(per_patch)) + 0.5) * patch_len / sfreq

    fig, ax = plt.subplots(figsize=(6, 3.1))
    ax.bar(centres, per_patch, width=patch_len / sfreq * 0.85,
           color="#4a6fa5", edgecolor="none")
    ax.axhline(1 / len(per_patch), ls="--", lw=1, color="#999",
               label="uniform attention")
    ax.set_xlabel("time after movement cue (s)")
    ax.set_ylabel("mean attention received")
    ax.set_title("Where the model looks, averaged over held-out runs")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    return per_patch.tolist()


if __name__ == "__main__":
    res = json.loads(pathlib.Path("results/results.json").read_text())
    print(table(res))
    print()
    per_patch = attention_figure(res, pathlib.Path("results/attention.png"))
    if per_patch:
        top = int(np.argmax(per_patch))
        patch_s = res["hyperparameters"]["patch_len"] / res["data"]["sfreq"]
        print(f"most attended window: {top * patch_s:.2f} to {(top + 1) * patch_s:.2f} s"
              f"  (uniform would be {1 / len(per_patch):.3f}, "
              f"observed max {max(per_patch):.3f})")
