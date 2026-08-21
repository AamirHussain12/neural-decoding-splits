# neural-decoding-splits

A transformer trained to decode a label from a multichannel neural time series will
report a number. This is a small, pre-registered study of how much of that number is
the model and how much is the way the epochs were split.

The short version: on 810 epochs of human EEG, the transformer memorised its training
set and generalised at chance under every protocol, while a classical CSP and LDA
pipeline reached 0.60 to 0.65. One of my five predictions held. The interesting result
is not the one I predicted.

## What this is, and what it is not

It is a protocol study on openly available data, run end to end on a laptop, with the
protocol and predictions committed to git before any model was trained
([`PROTOCOL.md`](PROTOCOL.md), commit `bbd54c4`).

It is not a neuroscience result and not a benchmark. This is scalp EEG, not local field
potential and not intracranial. 810 epochs is a small corpus. No claim here transfers
to another recording modality, and the numbers are not comparable to published
decoding work on this dataset, which uses more data per subject than three runs.

## Data

PhysioNet EEG Motor Movement/Imagery (EEGMMIDB) via MNE's `eegbci` loader. Subjects 1
to 18, runs 3, 7 and 11: cued execution of a left or right fist movement. 17 channels
over the motor strip, band-passed 7 to 30 Hz, resampled to 128 Hz, epochs of 0 to 3 s
after the cue. 45 epochs per subject, 810 in total, two near-balanced classes, chance
0.50.

Subject 1 was used to fix every hyperparameter and is excluded from all reported
numbers. Reported results are subjects 2 to 18.

## Model and baseline

A small transformer encoder written from its parts, so that the attention weights are
readable: patch embedding over 32-sample time windows (a token is all 17 channels at
one instant of the epoch), learned positional embeddings, two layers, four heads,
d_model 64, mean pooling, linear head. 102,850 parameters.

The baseline is CSP followed by LDA, the standard pipeline for this task, run under
every protocol so that the transformer's number is never reported on its own.

## Results

Identical model, preprocessing and number of gradient steps in every row. The only
thing that changes is which epochs may be trained on.

| Split protocol | Transformer (test) | Transformer (train) | CSP + LDA (test) | Folds |
|---|---|---|---|---|
| Random epoch split, pooled subjects (leaky, n_train 612) | 0.505 ± 0.043 | 0.983 | 0.630 ± 0.048 | 5 |
| Leave one subject out (clean, n_train 720) | 0.510 ± 0.073 | 0.978 | 0.601 ± 0.118 | 17 |
| One subject, held-out run (clean, n_train 30) | 0.541 ± 0.133 | 1.000 | 0.647 ± 0.166 | 17 |
| Random split, pooled subjects (leaky, n_train 30) | 0.507 ± 0.050 | 1.000 | 0.511 ± 0.058 | 5 |

Every fold is in [`results/results.json`](results/results.json). None were dropped.

## What the predictions said, and what happened

| # | Prediction | Outcome |
|---|---|---|
| P1 | The leaky random split scores at least 5 points above the within-subject block split | **False.** 0.505 against 0.541, and the difference goes the other way |
| P2 | Leave-one-subject-out is the lowest protocol and lands within 8 points of chance | **Half.** It is within 8 points of chance, but it is not the lowest; all four transformer rows are at chance |
| P3 | CSP with LDA beats the transformer under the within-subject block split | **True**, and it holds under all four protocols |
| P4 | The transformer's advantage over CSP with LDA is largest under the leaky split | **False.** There was no advantage under any protocol |
| P5 | Attention concentrates in the first half of the epoch | **False.** Attention is flat: the most attended window receives 0.084 where uniform is 0.083 |

## What I take from this

**A leak cannot inflate a model that has not learned anything generalisable.** My
central prediction assumed the transformer would exploit the shared-run leak. It could
not, because it had learned nothing that transferred even to the same subject's other
epochs. Leakage inflates a score only when there is a signal for it to inflate, which
means "we used a random split" is not on its own evidence that a number is wrong.

**The thing that actually decided accuracy was whose data it was.** CSP with LDA
trained on 30 epochs from one person (0.647) beats the same pipeline trained on 612
pooled epochs from seventeen people (0.630) and on 720 (0.601). At matched training
size the pooled version is worthless (0.511 against 0.647). Twenty times more data from
other people was worth less than a twentieth of it from the right person. Subject
identity is the dominant variable here, not sample count.

**Interpretation is downstream of generalisation.** I had planned to report which part
of the epoch the model attends to. The attention is uniform, and the model is at chance,
so the plot would have been a picture of nothing. A saliency or attention map is only
worth reading once the model it comes from has been shown to generalise, and that check
belongs before the figure, not after it.

**A transformer was the wrong instrument for this amount of data**, which is a boring
conclusion that had to be measured rather than assumed. The registered model reaches
training accuracy 0.98 with 720 training epochs.

## One post-hoc sweep, labelled as post-hoc

The registered model fit its training set and generalised at chance. Two cheap
explanations: too much capacity for 720 training epochs, or the wrong tokenisation for
this signal. Both were tested on leave-one-subject-out over the first six held-out
subjects, after the registered result existed, so this is exploration and not
confirmation ([`results/posthoc_capacity.json`](results/posthoc_capacity.json)).

| d_model | layers | patch (samples) | tokens | Test | Train |
|---|---|---|---|---|---|
| 16 | 1 | 32 | 12 | 0.459 ± 0.057 | 0.852 |
| 32 | 1 | 32 | 12 | 0.496 ± 0.079 | 0.929 |
| 64 | 2 | 32 | 12 | 0.530 ± 0.069 | 0.979 | 
| 32 | 1 | 64 | 6 | 0.530 ± 0.059 | 0.964 |
| 32 | 1 | 128 | 3 | 0.544 ± 0.052 | 0.982 |

Row three is the registered configuration.

Capacity is not the binding constraint. The smallest model was the worst on both train
and test, so this is not a case of a large model overfitting where a small one would
have generalised: the small model could not fit the training data either.

Coarsening the tokens moved the number in one direction, 0.496 to 0.544 as the patch
went from 32 to 128 samples at fixed capacity, which suggests the 32-sample token was
finer than the informative timescale. I want to be careful about how much weight that
carries: the spread across folds is 0.05 to 0.08, so none of these rows is
distinguishable from chance, and the best of them is still below the classical baseline
on the same protocol (0.601). It is a direction worth testing properly, not a result.

## Caveats I know about

- Three runs per subject is a small fraction of what EEGMMIDB offers. A larger corpus
  might move every row in the table, including the ones I draw conclusions from.
- The band-pass filter is applied to the continuous recording before epoching, so
  filter ringing can carry information across neighbouring epochs. This affects the
  leaky protocol most, and it is one reason P1 deserved a better test than I gave it.
- Fold counts differ by protocol (5 repeats against 17 subjects), so the standard
  deviations are not directly comparable between rows.
- One architecture, one seed per fold. The transformer rows are a statement about this
  configuration at this data size, not about transformers.

## Reproduce

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python src/data.py --subjects $(seq 1 18)     # downloads via MNE
.venv/bin/python src/tune_on_subject1.py                # hyperparameters, subject 1 only
.venv/bin/python src/run_experiment.py                  # the four protocols
.venv/bin/python src/report.py                          # table and attention figure
.venv/bin/python -m pytest tests/ -q                    # 10 tests
```

## Files

- [`PROTOCOL.md`](PROTOCOL.md) protocol and predictions, committed before any training
- [`docs/DECISIONS.md`](docs/DECISIONS.md) every decision taken after that commit, with
  its reason and whether it touches the results
- `src/model.py` the transformer, written out so attention is reachable
- `src/run_experiment.py` the four split protocols and the training loop
- `tests/` the protocol asserted in code: fold disjointness, that the leaky split really
  does leak, that the size-matched control is the size it claims, and that
  standardisation uses training statistics only
