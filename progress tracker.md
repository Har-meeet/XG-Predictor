# XG-Predictor Progress Tracker

SYDE 522 final project. Estimate the probability that a soccer shot becomes a goal from information available at the time of the shot. StatsBomb Open Data is the selected source.

[Project TL;DR](TLDR.md) · [Partner writing guide](REPORT%20HANDOFF.md) · [Design Decisions and Experimental Rationale](Design%20Decisions%20and%20Experimental%20Rationale.md) · [Final results](README.md#held-out-evaluation)

## Report coverage

Last reviewed December 17, 2026. **Pending** means the report section still needs to be written. **Outlined** means the research notes or instructor feedback cover part of the requirement. **Drafted** means a report section or result exists. **Verified** means it has been checked against the brief and its supporting evidence. Update the status and add a link to the supporting work as each item progresses.

| Report requirement | Coverage | Evidence so far | What would complete it |
| --- | --- | --- | --- |
| Abstract | Pending | The design rationale summarizes the research question and main finding. | Summarize the motivation, objective, methods, quantitative results, and conclusion using the held-out results. |
| Introduction and related work | Outlined | The [source map](Design%20Decisions%20and%20Experimental%20Rationale.md#research-influences) connects soccer and hockey work with project choices. | Write the background, explain the use case and metric choices, and cite the dataset and at least three relevant prior works. |
| Dataset and prediction target | Drafted | StatsBomb Open Data is the source. Each eligible shot event is one observation with a binary goal label. | The pinned release and context counts are documented below. Report the final counts and exclusions from the README. |
| Feature representation and scaling | Drafted | Instructor feedback emphasizes encoding and scaling. The design compares shot geometry and attributes with shot-time obstruction, pressure, and goalkeeper depth. | The frozen predictor lists and extracted features are documented in the README. Describe the matched development comparisons and selected held-out contrasts. |
| Choice of algorithms | Drafted | The study used a pooled comparison, regularized logistic regression for free kicks, and the all-data conversion rate for penalties. The first open-play comparison used logistic regression, decision tree, random forest, and XGBoost. | Explain the final lineup, justify each choice, and cover at least three lecture algorithms or document the rationale for a narrower lineup. |
| Hyperparameter experiments | Drafted | The [search design](README.md#hyperparameter-search-and-overfitting-checks) includes a 20-draw random search and a controlled grid on C. | Explain parameter effects with the controlled plots and note the limits of the search. Vary at least three parameters where three or more are relevant, per the detailed brief. |
| Training, validation, and test design | Drafted | Model selection used five match-grouped folds. Final evaluation used 635 held-out matches. | Cite the [fixed configurations](results/heldout-plan.json) and distinguish the follow-up from the equal-budget comparison. |
| Metrics and uncertainty | Drafted | The [test analysis](README.md#held-out-evaluation) reports Brier, log loss, calibration and 5,000 paired match resamples. | Confirm how the course counts five development folds toward repetition requirements. |
| Results, figures, and tables | Drafted | The [figure and table guide](README.md#guide-to-figures-and-tables) covers the 16 open-play and three logistic free-kick comparisons. [Held-out results](README.md#held-out-evaluation) include calibration and paired intervals. | Show model, parameter, and feature-set comparisons with legible labels, meaningful captions, confidence intervals, and references in the text. |
| Discussion and conclusion | Drafted | The [discussion guide](REPORT%20HANDOFF.md) covers calibration, uncertainty and limitations. | Interpret the measured effects and limitations, then summarize findings consistently with the abstract and introduction. |
| Format, citations, and final review | Outlined | The slides specify 6–8 pages in NeurIPS style. The detailed brief specifies a six-page IEEE body with references and appendices outside the limit, and has a SYDE 675 running header. | Confirm the required format with course staff, reconcile the report with the experiments actually run, verify citations, and cite ChatGPT use as directed by the detailed brief. |

## Current design

The [README and report handoff](README.md#report-handoff) document the dataset inclusion rules, rationale for the shot-time features, pooled and specialist model comparisons, split plan, training loss, and evaluation criteria. The historical data audit includes prior-event coverage because it was measured before the modeling scope was narrowed to shot-time information.

## Data audit

The local snapshot is `data/statsbomb-open-data-4b73468/` and is excluded from Git. The [audit results](results/shot-context-audit.json) include counts by shot type. Reproduce them with `python3 scripts/audit_shot_context.py data/statsbomb-open-data-4b73468/data`.

| Available context | Shots | Share of eligible shots |
| --- | ---: | ---: |
| Shooter coordinates | 107,918 | 100.0% |
| Shooter and at least one opposing outfield player | 106,718 | 98.9% |
| Shooter, opposing outfield player, and opposing goalkeeper | 106,615 | 98.8% |
| Shooter, opposing outfield player, opposing goalkeeper, and teammate | 105,274 | 97.5% |
| Previous event in the same possession | 101,911 | 94.4% |
| Linked prior pass with origin coordinates | 75,700 | 70.1% |
| Opposing outfield player coordinates and linked prior pass | 75,695 | 70.1% |
| Matching 360 frame with visible area | 10,367 | 9.6% |


The audit covers 107,918 eligible shots and 11,842 goals across 4,235 event files, excluding 363 shootout shots. The 360 subset has 10,367 matched shots and 1,135 goals, including 329 free kicks and 134 penalties. One source 360 file, `3845506.json`, contains invalid JSON. Its shots remain in the event-data counts.

An earlier event in the same possession may be any event type. A linked pass is a narrower feature source.

**Data limitation.** Ordinary shot freeze frames provide coordinates for recorded players, with no camera coverage information. Defenders inside the shooting lane or near the shooter may be unrecorded. A zero count therefore means zero recorded defenders in the region.

### Visible-area cross-check

The [visible-area audit](results/visible-shot-context-audit.json) compares ordinary freeze frames and matched 360 frames on the same shots. The 360 polygon must cover the full shooter-to-posts triangle or the on-pitch portion of the pressure area. Pressure radii are in StatsBomb pitch units. Position matching is one to one within one pitch unit.

| Region | Fully visible out of 10,367 matched shots | Ordinary frame available | Same outfield defender count | All 360 outfield defender positions matched when 360 recorded at least one |
| --- | ---: | ---: | ---: | ---: |
| Shot triangle | 8,628 | 8,510 | 5,495 / 8,510 (64.6%) | 1,708 / 3,680 (46.4%) |
| Pressure within 1 unit | 10,362 | 10,244 | 8,673 / 10,244 (84.7%) | 549 / 1,600 (34.3%) |
| Pressure within 2 units | 10,361 | 10,243 | 7,974 / 10,243 (77.8%) | 2,478 / 4,509 (55.0%) |
| Pressure within 3 units | 10,353 | 10,235 | 7,908 / 10,235 (77.3%) | 3,636 / 6,786 (53.6%) |


In the fully visible triangle subset with an ordinary frame, 537 shots show zero ordinary-frame outfield blockers and at least one in 360. Ordinary counts are lower on 905 shots and higher on 2,110. The two sources show substantial differences in the recorded positions. Treat 360 as a comparison source with known camera coverage. Exact coordinate agreement can be sensitive to camera annotation and region boundaries. The audit estimates agreement on the 360 subset only.

The ordinary freeze frames support testing defender and pressure features with wide dataset coverage. The [matched development comparison](README.md#random-search-results-for-the-report) assessed the positional bundle against the baseline. The visibility audit measured position agreement, not the effect of switching sources on model scores.

Reproduce with Shapely installed using `python3 -B scripts/audit_visible_shot_context.py data/statsbomb-open-data-4b73468/data`.

## Progress log

- **2026-12-17** — Completed the [TL;DR](TLDR.md) and partner handoff. All reported experiments are complete. The remaining work is report writing and course clarification.

- Added [Design Decisions and Experimental Rationale](Design%20Decisions%20and%20Experimental%20Rationale.md) with the research sources, architecture references, A–D hypotheses, follow-up decisions and evidence for the discussion.

- **2026-12-17** — Added [fresh-clone reproduction instructions](README.md#reproduce-from-a-fresh-clone), pinned dependencies, a verified StatsBomb download and isolated reruns. A clean copy with a fresh Python 3.14 environment and the cached upstream archive reproduced the decompressed shot table, all 11 held-out Brier scores to six decimals and all 28 importance estimates. One B validation fold per algorithm was spot-checked. The full search was not repeated during this setup check. Report validation also passed without private course files.

- **2026-12-17** — Completed [permutation importance](README.md#feature-importance) for the two frozen ensembles. Added [paired contrasts](results/importance-contrasts.csv), a [synthetic coverage example](results/coverage-example.png) and an [index of source data for all 12 figures](results/report-index.json). Rebuilt the report archive with PNG and SVG figures. Final typesetting and the course clarifications in the writing guide remain open.

- **2026-12-17** — [Calibration uncertainty audit](README.md#calibration-uncertainty-and-cancellation) completed with 50,000 match resamples. StatsBomb's 10–30% band showed underprediction after adjustment. The logistic model's near-perfect total varied across folds and resamples. Treat these as exploratory discussion findings. [Figure](results/calibration-gaps.png)

- **2026-12-17** — Selected 400 rounds before testing. [Held-out evaluation](README.md#held-out-evaluation) completed on 635 matches. XGBoost B scored 0.076071 on 15,236 open-play shots. Geometry logistic regression scored 0.063838 on 707 free kicks. Keep the holdout out of further selection. [Scores](results/heldout-scores.csv) · [Intervals](results/heldout-paired.csv) · [Figure](results/heldout-results.png)

- **2026-12-17** — Completed the [XGBoost B sensitivity check](README.md#xgboost-b-sensitivity-check) with 100 new fits. Depth 2 and the original learning rate held up. Moving from 246 to 400 rounds improved mean validation Brier by 0.000025 in aggregate and helped three of five folds. The equal-budget comparison retained 246 rounds. This preceded final selection and held-out testing. [Curves](results/xgboost-b-sensitivity.png) · [Table](results/xgboost-b-sensitivity.csv)

- **2026-12-17** — Completed the [D follow-up](README.md#results-of-the-combined-coverage-experiment) with 400 fits and paired comparisons against B and C. The existing whole-goal XGBoost candidate retained the lowest development Brier score. This preceded final selection and held-out testing.

- **2026-12-17** — Started the tracker using the course briefs, instructor feedback, and research notes. At that point the model lineup, feature sets, evaluation design and report format were open.

## Local context

- [Final project slide deck](context/2026%20-%20SYDE%20522%20-%20AI%20-%20Final%20Project.pdf)
- [Detailed report brief](context/2026%20-%20SYDE%20522%20-%20Final%20Project.pdf)
- [Instructor feedback](context/teacher_feedback.txt) (see the RESPONSE section)
- [xG research notes](context/XG%20Research.pdf)

The context files are local to this workspace and excluded by `.gitignore`.
