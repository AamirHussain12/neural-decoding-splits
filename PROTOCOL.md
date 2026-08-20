# Protocol

Committed before any model was trained. Anything decided after the first result is
recorded in `docs/DECISIONS.md` with the reason, so the two can be told apart.

## Question

A transformer trained to decode a label from a multichannel neural time series will
report a number. How much of that number is the model, and how much is the way the
epochs were divided into training and test sets?

## Data

PhysioNet EEG Motor Movement/Imagery Dataset (EEGMMIDB), via MNE's `eegbci` loader.
Runs 3, 7 and 11: cued execution of a left or right fist movement. Subjects 1 to 11.
17 channels over the motor strip, band-passed 7 to 30 Hz, resampled to 128 Hz,
epochs of 0 to 3 s after the cue. Two balanced classes, chance is 0.50.

This is scalp EEG, not local field potential, and not intracranial. It is the closest
openly available human neural time series I could run end to end on a laptop. The
question being asked here is about protocol, and protocol transfers; the numbers do
not, and no claim is made that they do.

## Model

A small transformer encoder over time patches. Each token is all 17 channels over one
32-sample window, so a token is a spatial pattern at an instant and the sequence is
its development over the epoch. Two layers, four heads, d_model 64, learned positional
embeddings, mean pooling, linear head. Attention weights from the last layer are
readable, because the architecture's only interpretive claim is which part of the
epoch it used.

## Baseline

CSP followed by LDA on the same epochs, the standard pipeline for this task. It is
here so that the transformer's number has something to be compared against under
every protocol, not only under the favourable one.

## Hyperparameters

Patch length 32, d_model 64, 4 heads, 2 layers, feed-forward 128, dropout 0.3,
AdamW at lr 1e-3 with weight decay 0.05, batch size 32, 40 passes over the training
set. No early stopping and no per-fold model selection, so no fold's test set can
influence its own training.

Every one of these was fixed on **subject 1 only**. Subject 1 is excluded from all
reported results. Subjects 2 to 11 are never used to choose anything.

## The three protocols

Identical model, identical preprocessing, identical number of gradient steps. The
only difference is which epochs may be trained on.

1. **`random_epoch`** Pool every epoch from every subject, shuffle, cut 80/20,
   stratified, five repeats. Epochs recorded seconds apart in the same run land on
   both sides of the cut. This is the split a quick benchmark uses.
2. **`within_subject_block`** Per subject: train on runs 3 and 7, test on run 11. The
   test data is a different recording block from the same person.
3. **`across_subject`** Leave one subject out. No epoch from the test subject is seen
   in training, which is the condition under which a decoder would actually be used
   on someone new.

Channel standardisation statistics are computed on the training epochs of each fold
and applied to the test epochs, never the reverse.

## Predictions

Written before running. Each one can be wrong, and if it is, the README says so.

- **P1** Under `random_epoch` the transformer scores at least 5 points higher than
  under `within_subject_block`.
- **P2** `across_subject` is the lowest of the three and lands within 8 points of
  chance.
- **P3** CSP with LDA beats the transformer under `within_subject_block`. A few
  hundred training epochs is the classical pipeline's territory, not a transformer's.
- **P4** The transformer's advantage over CSP with LDA is largest under
  `random_epoch`. If so, the flexible model is better at exploiting the leak than at
  solving the task, which is the uncomfortable version of this result.
- **P5** Mean attention is not uniform over the epoch and concentrates in the first
  half, around movement onset.

## What would make this study wrong

If `random_epoch` and `within_subject_block` agree to within a point or two, there is
no leak of the kind claimed here and P1 is simply false. That outcome gets reported in
the same table as any other.

## Metrics

Accuracy and balanced accuracy per fold; mean and standard deviation across folds.
Every fold is reported individually in `results/results.json`. No fold is dropped.
