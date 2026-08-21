# Decision log

Everything decided after the protocol was committed, with the reason.

| Date | Decision | Why | Affects results? |
|---|---|---|---|
| 2026-08-21 | Added a fourth protocol, `random_epoch_small`. | The tuning subject (subject 1, the only one the protocol allows me to look at before running) showed the problem: `within_subject_block` trains on about 30 epochs while `across_subject` trains on about 360. A gap between those two would then confound the split with the amount of training data. `random_epoch_small` is the leaky split cut down to the block protocol's training size, so there are now two size-matched contrasts: 324 leaky against 360 clean, and 30 leaky against 30 clean. | Adds a protocol. Changes no existing one. Decided before any reported subject was used. |
| 2026-08-21 | Report training accuracy per fold. | On subject 1 the model reached training accuracy 1.000 within 10 passes. Reporting the fit alongside the test score stops a low number from being read as undertraining. | No. Adds a reported column. |
| 2026-08-21 | Kept 40 training passes. | On subject 1, test accuracy did not improve between 10, 20, 40, 60 and 80 passes while training accuracy was already 1.000. 40 is enough to fit every protocol's training set and no protocol is undertrained. | No. |
| 2026-08-21 | Fixed a bug in `report.py` that summed attention over the wrong axis. | The stored attention is one vector per fold, not a matrix, so the mean was taken over a nonexistent axis and the script raised. It never touched a reported accuracy. | No. Plotting only. |
| 2026-08-21 | Ran `posthoc_capacity.py` after seeing the registered result. | To separate two explanations for the registered failure: capacity against tokenisation. It uses the reported subjects, so it is exploration. It is reported in its own README section, labelled post-hoc, and does not replace any registered number. | Adds an exploratory table. Registered results unchanged. |
| 2026-08-21 | Reported subjects 2 to 18 rather than 2 to 11. | Fifteen epochs per held-out run makes a single fold's accuracy very coarse, so more folds were needed for the means to mean anything. Decided while the data was being downloaded, before any protocol was run. | Yes, it sets the sample. Disclosed here and in the README. |
