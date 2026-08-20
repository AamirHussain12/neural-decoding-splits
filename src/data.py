"""Load the PhysioNet EEG Motor Movement/Imagery corpus into epoch tensors.

One epoch is one cued fist movement. We keep the subject and run each epoch came
from, because the split protocols in run_experiment.py are defined over those two
fields and not over epoch indices.
"""
from __future__ import annotations

import argparse
import pathlib

import numpy as np

# Motor cortex and neighbours. Restricting the montage keeps the input projection
# small enough that a transformer trained on ~1k epochs is not hopeless.
PICKS = [
    "FC3", "FC1", "FCz", "FC2", "FC4",
    "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
    "CP3", "CP1", "CPz", "CP2", "CP4",
]

# Runs 3, 7 and 11 are motor execution of the left or right fist. T1 is left, T2 is
# right. Execution rather than imagery: an easier problem, chosen deliberately so
# that a real above-chance signal exists and the split protocol is what varies.
RUNS = (3, 7, 11)
# MNE forbids the event code 0, so annotations map to 1/2 and then to labels 0/1.
ANNOT_ID = {"T1": 1, "T2": 2}
CODE_TO_LABEL = {1: 0, 2: 1}          # 0 = left fist, 1 = right fist

L_FREQ, H_FREQ = 7.0, 30.0   # mu and beta, the standard band for motor decoding
SFREQ = 128.0
TMIN, TMAX = 0.0, 3.0


def load_subject(subject: int, runs=RUNS):
    """Return (X, y, run_ids) for one subject. X is (n_epochs, n_channels, n_times)."""
    import mne
    from mne.datasets import eegbci
    from mne.io import read_raw_edf

    mne.set_log_level("ERROR")

    try:
        paths = eegbci.load_data(subjects=[subject], runs=list(runs), update_path=True)
    except TypeError:                      # older mne signature
        paths = eegbci.load_data(subject, list(runs), update_path=True)

    xs, ys, run_ids = [], [], []
    for run, path in zip(runs, paths):
        raw = read_raw_edf(path, preload=True)
        eegbci.standardize(raw)
        raw.set_montage("standard_1005", on_missing="ignore")
        raw.filter(L_FREQ, H_FREQ, fir_design="firwin", verbose="ERROR")
        raw.resample(SFREQ, verbose="ERROR")

        events, event_map = mne.events_from_annotations(raw, event_id=ANNOT_ID)
        if not len(events):
            continue
        picks = [c for c in PICKS if c in raw.ch_names]
        if len(picks) != len(PICKS):
            raise RuntimeError(f"subject {subject} run {run}: missing channels "
                               f"{sorted(set(PICKS) - set(picks))}")
        epochs = mne.Epochs(
            raw, events, event_id=event_map, tmin=TMIN, tmax=TMAX,
            picks=picks, baseline=None, preload=True, verbose="ERROR",
        )
        data = epochs.get_data(copy=True) * 1e6          # volts to microvolts
        labels = np.array([CODE_TO_LABEL[c] for c in epochs.events[:, 2]])
        xs.append(data.astype(np.float32))
        ys.append(labels.astype(np.int64))
        run_ids.append(np.full(len(labels), run, dtype=np.int64))

    if not xs:
        raise RuntimeError(f"subject {subject}: no usable epochs")
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(run_ids)


def build(subjects, out_path: pathlib.Path):
    X, y, subj, run = [], [], [], []
    for s in subjects:
        xs, ys, runs = load_subject(s)
        X.append(xs)
        y.append(ys)
        subj.append(np.full(len(ys), s, dtype=np.int64))
        run.append(runs)
        print(f"subject {s:>3}: {len(ys):>4} epochs, "
              f"{xs.shape[1]} channels, {xs.shape[2]} samples, "
              f"class balance {np.bincount(ys, minlength=2)}")

    X = np.concatenate(X)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        X=X, y=np.concatenate(y), subject=np.concatenate(subj), run=np.concatenate(run),
        sfreq=SFREQ, channels=np.array(PICKS),
    )
    print(f"\nwrote {out_path}  X={X.shape}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", type=int, nargs="+",
                    default=list(range(1, 11)))
    ap.add_argument("--out", type=pathlib.Path,
                    default=pathlib.Path("data/epochs.npz"))
    args = ap.parse_args()
    build(args.subjects, args.out)
