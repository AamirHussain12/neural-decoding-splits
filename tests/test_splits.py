"""The protocol is only real if it is enforced in code, so it is tested."""
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from run_experiment import (folds_across_subject, folds_random_epoch,   # noqa: E402
                            folds_random_epoch_small,
                            folds_within_subject_block, standardise)


@pytest.fixture
def meta():
    subjects = np.repeat([2, 3, 4], 30)
    runs = np.tile(np.repeat([3, 7, 11], 10), 3)
    y = np.tile([0, 1], 45)
    return {"y": y, "subject": subjects, "run": runs}


def test_every_protocol_has_disjoint_train_and_test(meta):
    for fold_fn in (folds_random_epoch, folds_within_subject_block,
                    folds_across_subject, folds_random_epoch_small):
        folds = list(fold_fn(meta))
        assert folds, f"{fold_fn.__name__} produced no folds"
        for name, train, test in folds:
            assert not set(train) & set(test), f"{fold_fn.__name__}/{name} overlaps"
            assert len(test) > 0 and len(train) > 0


def test_within_subject_block_tests_on_a_different_run_of_the_same_person(meta):
    for name, train, test in folds_within_subject_block(meta):
        assert set(meta["subject"][train]) == set(meta["subject"][test])
        assert set(meta["run"][test]) == {11}
        assert 11 not in set(meta["run"][train])


def test_across_subject_never_sees_the_test_subject(meta):
    for name, train, test in folds_across_subject(meta):
        assert not set(meta["subject"][train]) & set(meta["subject"][test])
        assert len(set(meta["subject"][test])) == 1


def test_random_epoch_does_leak_runs_across_the_cut(meta):
    """Not a defect. This protocol exists in order to measure that leak."""
    leaked = False
    for name, train, test in folds_random_epoch(meta, n_repeats=3):
        keys_train = {(s, r) for s, r in zip(meta["subject"][train], meta["run"][train])}
        keys_test = {(s, r) for s, r in zip(meta["subject"][test], meta["run"][test])}
        leaked |= bool(keys_train & keys_test)
    assert leaked, "random_epoch is supposed to share runs across the cut"


def test_size_matched_control_matches_the_block_protocol(meta):
    """The control is only a control if its training set is the size it claims."""
    block_sizes = [len(tr) for _, tr, _ in folds_within_subject_block(meta)]
    for name, train, test in folds_random_epoch_small(meta, n_repeats=3):
        assert abs(len(train) - int(np.median(block_sizes))) <= 1, len(train)
        assert set(np.bincount(meta["y"][train], minlength=2)) != {0}


def test_standardisation_uses_training_statistics_only():
    rng = np.random.default_rng(0)
    train = rng.normal(5.0, 2.0, size=(40, 4, 64)).astype(np.float32)
    test = rng.normal(-3.0, 7.0, size=(10, 4, 64)).astype(np.float32)
    tr_s, te_s = standardise(train, test)
    assert abs(tr_s.mean()) < 1e-4          # train is centred by its own statistics
    assert abs(te_s.mean()) > 0.5           # test is not, because it must not be
