# XG-Predictor

[Project TL;DR](TLDR.md) · [Start here for the report](REPORT%20HANDOFF.md) · [Design Decisions and Experimental Rationale](Design%20Decisions%20and%20Experimental%20Rationale.md) · [Feature importance](#feature-importance) · [Figure and data index](results/report-index.json)

SYDE 522 final project. Estimate the probability that a soccer shot becomes a goal from information available at the time of the shot. The project uses a pinned StatsBomb Open Data snapshot with 107,918 eligible shots across 4,235 matches.

[Final held-out results](#held-out-evaluation) · [Calibration and paired comparisons](results/heldout-results.png)

## Reproduce from a fresh clone

Run commands from the repository root. The reference environment used CPython 3.14.6 on Apple silicon macOS, CPU training and four threads for the ensembles. Use Python 3.14, a virtual environment and the [pinned packages](requirements.txt). On macOS, install the OpenMP runtime with `brew install libomp` if XGBoost cannot load `libomp.dylib`.

```sh
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python scripts/package_report.py --verify-only
```

On Windows, use `py -3.14 -m venv .venv` and activate with `.venv\Scripts\Activate.ps1` in PowerShell. The file check validates the published CSV and JSON contents against the index, checks figures, and reconciles importance results. It does not require the dataset.

### Choose a rerun

The [runner](scripts/reproduce.py) automatically fetches the pinned data on first use. Pick one command. Each mode runs its own preparation and validation steps. Allow roughly 20 GB free for download, extraction and outputs. Full training takes substantially longer than refitting the selected models.

| Command | What it produces |
| --- | --- |
| `python scripts/reproduce.py prepare` | Rebuilds the 107,918-shot feature table, uses the saved context audit, validates the extraction and checks all match assignments against the reference. |
| `python scripts/reproduce.py final` | Uses the saved [development selections](results/selected-models.csv) and [final plan](results/heldout-plan.json), refits all seven pipelines, scores the test matches, builds the held-out report and computes permutation importance. |
| `python scripts/reproduce.py full` | Runs both raw-data audits, the original screen, controlled grid, random searches, XGBoost follow-up, development benchmark, final evaluation, importance, calibration audit and all figures. |

Reruns write to `reproduction/<mode>/results/` and `reproduction/<mode>/data/derived/`. The runner refuses a nonempty destination. To repeat a run, pass a new directory such as `--output reproduction/final-2`. The reference files in `results/` remain intact. Final and full runs compare all eleven model and benchmark rows with the reference counts and Brier scores (absolute tolerance 0.00001). Numerical libraries and platforms may produce small differences. Replaying the original test is a reproducibility check. It does not supply a new independent holdout.

### Data and attribution

[StatsBomb Open Data](https://github.com/hudl/open-data/tree/4b73468fc5b0f1950f9f66fada70ad3a4f9327cb) supplies the events. The [downloader](scripts/download_data.py) uses the complete commit ID in [prepare_shot_data.py](scripts/prepare_shot_data.py), checks all 8,977 data JSON files against a fingerprint of the Git tree and preserves the upstream README and license. Existing files are checked before reuse. If verification fails, inspect and move the existing folder aside before retrying. The code license applies to this project's code. Follow [StatsBomb's attribution and logo instructions](https://github.com/hudl/open-data#terms--conditions) for publications.

To download separately, use `python scripts/download_data.py`. For an offline rerun, first use `python scripts/download_data.py --archive /path/to/open-data-4b73468.tar.gz` with the GitHub tar.gz archive for the exact revision. The installer stages files under `data/` and publishes the directory only after verification.

### Repository contents

- `scripts/` holds the source. `results/` contains the split, selected configurations, tables, figures and small final prediction file.
- `data/`, `reproduction/`, large intermediate predictions, virtual environments, machine caches, local course materials and the generated ZIP stay outside Git. Links to course files under `context/` require those files locally.
- Individual script commands below describe the original in-place workflow. They can rewrite outputs under `results/`. Use the isolated runner for a fresh reproduction.

## Training and reporting scripts

- [Prepare the data](scripts/prepare_shot_data.py) and [validate the features and split](scripts/validate_shot_data.py).
- [Train the development models](scripts/train_development.py). See `random_candidates()` for the four estimators and search distributions and `run()` for the predictors, training folds and scoring. Use `--random` for A–C and free kicks, `--combined` for D, and `--detailed` for the controlled sensitivity grid. The default runs the original three-setting screen.
- [Generate the comparison figures and tables](scripts/report_development.py) and [plot the controlled overfitting checks](scripts/plot_sensitivity.py).

## Scope and dataset

The model estimates scoring probability from the situation at the moment a shot is taken. This provides a reference for comparing a player's goals with the sum of their shot-time xG. Prior events and match state are outside the modeling scope. Interpret goals minus xG in light of shot volume and uncertainty.

Use the [pinned StatsBomb Open Data snapshot](https://github.com/hudl/open-data/tree/4b73468fc5b0f1950f9f66fada70ad3a4f9327cb). Build one row per recorded shot in regulation or extra time with a known outcome and valid shooter coordinates. Include in-match penalties and all recorded outcomes. Exclude shootouts because they follow a different format. The binary target is 1 for a goal and 0 for every other eligible outcome. Keep shot and match IDs for joins and splitting. Exclude shot outcome, shot end location, and provider xG from the predictors.

The analysis retained the natural shot mix within each shot type. We used predicted probability bands to assess calibration after fitting, with counts to identify sparse bands.

### Missing-data policy

Keep all eligible shots in the master table and preserve the saved match assignments. For **open play and direct free kicks**, use complete cases across the union of the frozen shot-time predictors. Within each existing partition, use the same complete shots for the geometry baseline and richer feature comparisons. This keeps changes in the evaluation sample from driving differences between models.

| Shot type | Eligible | Excluded for incomplete predictors | Retained |
| --- | ---: | ---: | ---: |
| Open play | 101,911 | 126 (0.12%) | 101,785 |
| Direct free kick | 4,773 | 1 (0.02%) | 4,772 |
| Penalty baseline | 1,194 | 0 | 1,194 |

The excluded open-play shots include 30 goals. Report exclusions alongside results because the excluded shots can differ from the retained shots. For **penalties**, calculate the constant conversion rate from all 1,194 eligible penalties. It requires the outcome only, so keeper position availability does not affect inclusion.

Ordinary freeze frames supply recorded coordinates without camera coverage information. Zero obstruction means zero coverage from recorded players. The 360 subset provides a separate visibility cross-check. [Shot context audit](results/shot-context-audit.json) · [Visible-area audit](results/visible-shot-context-audit.json)

## Shot-time inputs

See [why we chose A–D](Design%20Decisions%20and%20Experimental%20Rationale.md#the-four-feature-sets) and [the research influences](Design%20Decisions%20and%20Experimental%20Rationale.md#research-influences) for the hypotheses behind these inputs.

| Feature group | Inputs and rationale |
| --- | --- |
| Shot geometry and attributes | Open-play A uses distance to goal center, angle between the posts, body part and technique. Coordinates derive geometry. Shot type routes observations and enters the pooled comparator. |
| Goalmouth obstruction | Coverage by opposing outfield players, teammates, and the goalkeeper. Compare whole-goal coverage with coverage in the near-post, middle, and far-post thirds to test whether the location of the opening matters. |
| Pressure | Start with nearest opposing outfield defender distance. Defender counts remain a possible extension. Use all directions because a player can contest the shot from beside or behind the shooter. |
| Goalkeeper depth | Measure perpendicular distance off the goal line. An interaction with shot distance is plausible, since an advancing keeper can close down a nearby shot and expose space for a chip. |

Approximate each recorded player as a disk and project it onto the angular opening from the shooter to the posts. Count intersections before the goal line and merge overlapping intervals. A nearby defender can contribute to obstruction and pressure. The two features measure different effects, and player coordinates are intermediate values for computing them. Use a consistent convention for centerline shots. The disk radius stayed fixed and pressure used continuous distance. A 2D snapshot cannot measure player reach, motion, or a potential shot's height.

The project-specific experiment asks whether **where the goal is open and who covers it** improves probability estimates beyond total coverage. Compare these representations directly because overall coverage within a group is a weighted average of its segment values. A possible extension compares the largest uninterrupted opening with total open angle. StatsBomb's published work establishes precedent for projected obstruction and keeper positioning. We compared our own representations on the same development shots. [StatsBomb methodology](https://blogarchive.statsbomb.com/articles/soccer/upgrading-expected-goals/) · [KU Leuven feature study](https://dtai.cs.kuleuven.be/static/sports/blog/illustrating-the-interplay-between-features-and-models-in-xg/)

## Models by shot type

| Shot type | Audited shots | Final model and rationale |
| --- | ---: | --- |
| Open play | 101,911 | XGBoost B with 400 rounds was selected on validation. Open play supplied the largest sample for comparing algorithms and feature sets. |
| Direct free kicks | 4,773 | Regularized logistic regression with distance and angle achieved the lowest validation Brier. We also tested outfield obstruction and keeper depth because of the defensive wall. |
| Penalties | 1,194 | Assign the observed conversion rate of 913 goals in 1,194 attempts, or 0.765 xG per penalty. The shot location is essentially fixed, and keeper depth is available for only 127 of 1,194 penalties. The constant estimate gives every eligible penalty a consistent xG value. |

The pooled logistic comparator trained on open play and direct free kicks with shot type as an input. We evaluated it and the geometry specialist on the same held-out free kicks. The penalty conversion rate is descriptive. Other rare shot types remain labeled in the master table and outside performance comparisons.

### Why penalties use the full-sample conversion rate

A penalty starts from a fixed spot, so the main spatial predictors used for open play and free kicks offer little variation. Keeper depth is available for only 127 attempts, and nearest-defender distance is available for only three. The observed sample gives us a direct estimate of one shared probability. Divide 913 goals by 1,194 attempts and assign the resulting **0.765 xG** to every penalty. Using all eligible attempts makes the estimate more precise than setting aside some labels solely for this descriptive calculation.

Calculating the mean estimates a single probability from the outcomes. No feature-based model or hyperparameter search is needed. Because all penalty outcomes contribute to the estimate, a score on those same penalties would be in-sample. Keep the penalty conversion rate outside the held-out Brier and calibration comparisons for open play and free kicks. In player summaries, report non-penalty xG separately and add the constant per penalty if reporting total xG.

## Split, training, and evaluation

1. **Split by match.** We reserved 635 matches for testing and used five match-grouped folds across 3,600 development matches. All shots from a match shared its assignment.
2. **Fit within training folds.** Each fold learned its preprocessing and model parameters from its training matches. Logistic regression and XGBoost used binary logistic loss. The decision tree and random forest used impurity-based splits.
3. **Select using validation.** We used mean validation Brier to choose settings. The original comparisons used matched folds and equal random-search budgets. The 400-round choice came from a subsequent XGBoost B sensitivity check.
4. **Evaluate fixed models.** We refit on the development matches and evaluated on the reserved matches. We reported Brier, log loss, calibration and paired differences with match-level uncertainty. The holdout has been used. Subsequent calibration and feature importance analyses were exploratory.

See the [progress tracker](progress%20tracker.md) for report coverage. Development and [final evaluation](#held-out-evaluation) are complete.

## Frozen feature sets and split

The [preparation script](scripts/prepare_shot_data.py) writes the shot-level CSV and saves a [match manifest](results/match-split.csv) and [feature and split summary](results/shot-preparation.json). Match IDs, competition and season, shot IDs, and the binary goal label are metadata or target columns. The summary gives the explicit predictor lists.

| Feature set | Columns added to the geometry and shot-attribute baseline |
| --- | --- |
| Geometry | Distance to goal center, goal angle in radians, body part and technique form open-play A. Free-kick geometry uses distance and angle only. |
| Pressure | Nearest recorded opposing outfield defender distance in pitch units. |
| Whole-goal obstruction | Angular coverage fractions for recorded opposing outfield players, teammates, the goalkeeper, and their combined union. |
| Segmented obstruction | The same groups measured over the physical near-post, middle, and far-post thirds. Compare with whole-goal obstruction on the same shots. |
| Keeper depth | Perpendicular distance from the recorded opposing goalkeeper to the goal line, in pitch units. |

The initial player disk diameter is **41.1 cm**, the mean biacromial breadth of **7,476 U.S. males aged 20 and older** in NHANES III, 1988–1994. The radius is **20.55 cm**, scaled to the StatsBomb coordinate system using eight goal-width pitch units per 7.32 metres. The resulting radius is approximately **0.225 pitch units**. This is a single fixed silhouette approximation for all players and matches. The source measured shoulder breadth in a general adult population. Individual stature, football stance, and reach can vary. [CDC reference data, Table 21](https://stacks.cdc.gov/view/cdc/5301/cdc_5301_DS1.pdf) · [StatsBomb goal coordinates](https://raw.githubusercontent.com/statsbomb/open-data/master/doc/StatsBomb%20Open%20Data%20Specification%20v1.1.pdf#page=35) · [IFAB Law 1](https://www.theifab.com/laws/latest/the-field-of-play/)

Distances are in StatsBomb pitch units. A centered shot uses the lower-y third as the near-post tie convention. Combined coverage describes the union over recorded groups. A blank CSV field preserves unavailable or undefined geometry, such as an unrecorded keeper or an undefined shooting angle for a shot on the goal line. Availability fields track whether usable coordinates were recorded. The first comparison uses complete cases as described above.

The split uses seed **522**, a roughly **15% test holdout**, and **five development folds**. Allocation is grouped by match and distributed across competition-season strata. Files lacking that metadata are retained in an unknown stratum. A development match's fold is its validation fold, with the other four development folds available for training. The manifest assigns **635 matches to test** and **3,600 to development**, with 720 matches per validation fold. The table contains **107,918 shots** and **11,842 goals**. Validation spot-checked 27 raw shot events and reconciled shot and goal totals to the coverage audit.

```sh
python3 -B scripts/prepare_shot_data.py data/statsbomb-open-data-4b73468/data data/derived/shot-features-v1.csv.gz results
python3 -B scripts/validate_shot_data.py data/statsbomb-open-data-4b73468/data data/derived/shot-features-v1.csv.gz results
```

The generated shot table `data/derived/shot-features-v1.csv.gz` is kept locally. The [validation report](results/shot-feature-validation.json) records geometry checks, full-table checks, split verification, and raw-event spot checks.

## First development comparison

Reproduce with `python3 -B scripts/train_development.py` from the repository root. The initial run used Python 3.14.6, NumPy 2.4.6, pandas 3.0.3, scikit-learn 1.9.0, XGBoost 3.4.1, and threadpoolctl. The saved split fixes the folds. Each fold learns its own numeric standardization and categorical one-hot encoding from its training matches. The common complete-case filter uses all frozen predictor columns. The first comparison uses a subset of those columns to isolate the contribution of player positions.

| Open-play experiment | Predictors |
| --- | --- |
| A | Distance, goal angle, body part, and technique |
| B | A plus nearest defender distance, keeper depth, and whole-goal coverage for each player group and their union |
| C | Same as B with the twelve group-by-third coverage fractions in place of the four whole-goal fractions |

Each open-play combination has three candidate configurations. The first pass varies logistic inverse regularization strength, pairs tree depth with minimum leaf size for the tree and forest, and pairs boosting depth with tree count for XGBoost. These paired settings screen different levels of model complexity. Isolating individual parameter effects requires follow-up sweeps. The forest uses 100 trees and boosting uses a learning rate of 0.05. Tree random seeds use 522 plus the fold number.

For direct free kicks, compare logistic regression using distance and goal angle with a version adding whole-goal opposing outfield coverage and keeper depth. The pooled logistic model adds shot type and trains on both open play and direct free kicks. All three are scored on the same development free kicks.

Select the lowest mean Brier score across the five validation folds for each model and experiment. The standard deviation across folds describes variability. Selection and scoring use the same folds, so these are exploratory development estimates. The [fold scores](results/development-fold-scores.csv) and [configuration summary](results/development-summary.csv) record settings and results. Selected predictions are saved locally in `results/development-predictions.csv.gz` for paired comparisons and calibration plots.

### Initial results

Mean validation Brier score across five folds, with lower values indicating smaller probability errors. Every open-play comparison uses the same 86,549 development shots.

| Model | A · Baseline | B · Whole goal | C · Thirds |
| --- | ---: | ---: | ---: |
| Logistic regression | 0.080645 | 0.076101 | 0.076189 |
| Decision tree | 0.081105 | 0.077818 | 0.078902 |
| Random forest | 0.080752 | 0.075592 | 0.075949 |
| XGBoost | 0.080401 | 0.075433 | 0.075482 |

All four models improved from A to B. B bundles pressure, keeper depth, and coverage, so the individual contributions remain unresolved. C produced slightly higher errors than B across all four algorithms. The gap for XGBoost was only 0.000049. See the subsequent random-search analysis for paired intervals.

On 4,065 development free kicks the geometry specialist scored 0.059457, the positional specialist 0.059587, and the pooled logistic comparison 0.060035. The test set remained unused during this screen.

## Hyperparameter search and overfitting checks

The first comparison screened three configurations per model and feature set. For A and B, logistic regression used L2 with C in {0.01, 0.1, 1}. Tree depth and minimum leaf size were paired as (4, 100), (7, 50), and (10, 25) with Gini impurity. The forest used (8, 40), (14, 15), and (unlimited, 5) with 100 trees. XGBoost paired depth and rounds as (2, 100), (4, 150), and (6, 150) at learning rate 0.05. The three free-kick comparisons each used the same three L2 strengths. The original C screen used the same budget as A and B.

### Random search for model selection

For the academic foundations of the four algorithms, see [architecture sources and choices](Design%20Decisions%20and%20Experimental%20Rationale.md#architecture-sources-and-choices). The implementation references below document the controls used in the experiments.

Run `python3 -B scripts/train_development.py --random` with the environment listed above. Use this equal-budget search for selecting configurations and comparing feature sets. The grid below diagnoses sensitivity to individual parameters. Random sampling explores more distinct values of continuous parameters within a fixed budget, especially if only a few dimensions drive performance. The choice of 20 draws is a project compute budget. The literature motivates the method and the model controls. The exact limits and seed are project choices. [Bergstra and Bengio, 2012](https://jmlr.org/papers/v13/bergstra12a.html)

Seed 522 generates 20 configurations per algorithm. Each algorithm reuses its draws across the five folds and all three open-play representations. The free-kick branch uses logistic regression only to reserve report space for the main comparison. Its two specialist feature sets and pooled comparator share the same logistic settings. This gives 1,200 open-play fits and 300 free-kick comparison fits. Integer ranges are inclusive. Log-uniform sampling gives equal weight to equal multiplicative changes, such as doubling a learning rate.

| Algorithm and architecture | Sampled hyperparameters | Rationale and fixed choices |
| --- | --- | --- |
| Logistic regression maps a linear score to a goal probability with a sigmoid. | Inverse regularization C log-uniform from 0.001 to 10. L1 or L2 with equal probability. | A linear baseline tests whether the engineered geometry is informative without learned interactions. Smaller C means stronger shrinkage. L1 can remove features, while L2 can share weight across correlated inputs. Use liblinear for both penalties with a 1,000-iteration limit. [Logistic regression reference](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html) |
| A decision tree recursively splits shots into leaves and estimates each leaf's goal fraction. | Maximum depth 3–12, minimum leaf size rounded from a log-uniform draw between 10 and 316.23, Gini or entropy. | Depth controls the number of successive decisions. Leaf size limits unstable local estimates. The two criteria prioritize different reductions in impurity. Use best splits across all features and zero pruning penalty. [Decision tree reference](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html) |
| A random forest averages tree probabilities from bootstrap samples with randomized feature subsets. | Depth 6–22, minimum leaf size rounded from a log-uniform draw between 3.16 and 100, tree count 50–150. | Averaging allows us to test deeper trees and smaller leaves while controlling variance. Tree count trades computation against averaging stability. Use Gini and the square-root feature rule at each split. [Random forest reference](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html) |
| XGBoost builds trees sequentially to reduce binary logistic loss. Each tree changes the running log odds. | Depth 2–7, boosting rounds 80–350, learning rate log-uniform from 0.01 to 0.20. | Compare shallow and richer interactions while varying the size and number of updates. Use histogram splits, full row and column sampling, and default L2 leaf regularization. [XGBoost parameter reference](https://xgboost.readthedocs.io/en/stable/parameter.html) |

**Why the learning-rate range depends on rounds.** Each new tree contributes its output multiplied by the learning rate. Reducing the rate tenfold usually calls for a larger round budget. At the 350-round ceiling, the product of rate and rounds is 3.5 at 0.01 and 0.35 at 0.001. This is a scale illustration only, since each tree is learned from the current ensemble. The 0.20 upper bound lets us test faster corrections and watch for validation degradation. If strong configurations cluster at the low-rate, high-round boundary, investigate lower rates with more rounds. A finite search cannot establish a global optimum. [XGBoost tuning guide](https://xgboost.readthedocs.io/en/stable/tutorials/param_tuning.html)

**How to read the outputs.** The [random-search fold scores](results/random-fold-scores.csv) include training and validation Brier and log loss. Brier is the selection criterion. Log loss highlights confident errors. The [configuration summary](results/random-summary.csv) gives each setting's mean validation Brier, fold standard deviation, mean training Brier, and mean gap. The [calibration table](results/random-calibration.csv) groups selected out-of-fold probabilities into occupied 0.1-wide intervals from bin 0 through bin 9, including 1 in the final bin. Compare the observed goal fraction with the mean estimate in each bin and consider the sample count. Validation estimates can be optimistic because the same folds guided selection. The test set stayed locked until the design was finalized. [Cross-validation and model selection](https://scikit-learn.org/stable/modules/cross_validation.html) · [KU Leuven on xG evaluation](https://dtai.cs.kuleuven.be/sports/blog/how-data-availability-affects-the-ability-to-learn-good-xg-models/) · [Preprocessing and leakage](https://scikit-learn.org/stable/common_pitfalls.html)

### Expanded search on segmented coverage

The follow-up keeps the original A, B, and free-kick settings and evaluates every combination in the following finite grids for C. This lets us change one setting at a time while holding the others fixed. The expanded C search has a larger selection budget, so use the original equal-budget results for the feature comparison.

| Algorithm | Values crossed | Configurations | Reason for the range |
| --- | --- | ---: | --- |
| Logistic regression | C = 0.01, 0.1, 1 × L1 or L2 | 6 | Tenfold steps vary shrinkage. L1 can set coefficients to zero, while L2 shrinks correlated coverage terms together. L1 uses liblinear and L2 uses LBFGS, so the penalty comparison also changes solver and intercept treatment. |
| Decision tree | Depth 4, 7, 10 × minimum leaf size 25, 50, 100 × Gini or entropy | 18 | Depth limits interactions. Larger leaves stabilize estimated scoring rates. The criterion changes how splits are chosen. |
| Random forest | Depth 8, 14, unlimited × minimum leaf size 5, 15, 40 × 50 or 100 trees | 18 | Depth and leaf size control individual tree complexity. Doubling tree count tests how much averaging helps. |
| XGBoost | Depth 2, 4, 6 × 100, 150, 300 rounds × learning rate 0.025, 0.05, 0.1 | 27 | Depth controls interactions. Smaller updates may need more rounds, so tune step size and rounds jointly. |

Reproduce with `python3 -B scripts/train_development.py --detailed` followed by `python3 -B scripts/plot_sensitivity.py` with Matplotlib installed. The expanded run covers 102 configurations across all experiments and five folds per configuration. It includes the initial settings. The [fold scores](results/sensitivity-fold-scores.csv) give the training and validation errors for each fit. The [summary](results/sensitivity-summary.csv) marks the lowest mean validation Brier score in each experiment and algorithm pair. The search identifies the best observed setting within each grid. Hyperparameters outside these ranges remain unexplored.

### Interpreting generalization

Each fit uses four development folds and scores the fifth. All shots from a match stay together. Preprocessing is fitted inside the training fold. For the pooled model, both diagnostic scores use free kicks so the comparison holds shot type constant. The generalization gap is validation Brier minus training Brier. A widening positive gap alongside worse validation error as capacity increases is evidence of overfitting. A gap alone can arise from ordinary sampling variation. Fold standard deviations are descriptive because folds share training matches.

![Training and validation Brier scores for controlled parameter changes](results/overfitting-checks.png)

The segmented-coverage grid shows two examples of rising validation error while training error falls. With the Gini tree and 25 shots per leaf, increasing maximum depth from 7 to 10 reduced training Brier from 0.075713 to 0.071815 and increased validation Brier from 0.079247 to 0.080485. With XGBoost depth 6 and rate 0.1, increasing from 100 to 300 rounds reduced training Brier from 0.068681 to 0.059970 and increased validation Brier from 0.075657 to 0.076617. These patterns support selecting capacity by held-out performance. The final test estimates remain pending.

### Random-search results for the report

These are five-fold development Brier scores after 20 draws per algorithm and feature set. The same 86,549 open-play shots appear in each comparison. The primary metric favors lower values.

| Model | A · Baseline | B · Whole goal | C · Thirds | B training Brier | B validation minus training |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic regression | 0.080645 | 0.076104 | 0.076188 | 0.076033 | 0.000070 |
| Decision tree | 0.081069 | 0.077808 | 0.078477 | 0.075548 | 0.002260 |
| Random forest | 0.080620 | 0.075518 | 0.075912 | 0.065355 | 0.010163 |
| XGBoost | 0.080380 | 0.075391 | 0.075460 | 0.073852 | 0.001539 |

Adding whole-goal positioning, pressure, and keeper depth improved all four models. For XGBoost, B minus A was −0.004988 (95% paired interval −0.005412 to −0.004576). C minus B was +0.000068 (−0.000092 to +0.000242), leaving the benefit of segmentation unresolved. The leading B configuration used depth 2, 246 rounds, and learning rate 0.15727. The C configuration used depth 5, 334 rounds, and rate 0.03660. The leading rates were inside the sampled range. The current data give little reason to extend the search below 0.01 at the present round budget.

The 4,065 direct free kicks yielded mean validation Brier scores of 0.059457 for geometry alone, 0.059564 for the positional specialist, and 0.059943 for the pooled fit. The positional change from geometry alone was +0.000107 (95% paired interval +0.000059 to +0.000157). The absolute differences are small. Geometry was selected for final refitting.

### D · Whole-goal and segmented coverage together

**Why we added D.** C replaced the four whole-goal features with twelve segment features. That comparison changed two things at once. It removed the aggregate measurements and added spatial detail. C's slightly higher mean error across all four algorithms left open whether the extra detail could help when total obstruction was also directly available. This follow-up was proposed after reviewing A–C, so its results are exploratory.

The six common inputs for B, C, and D are distance, angle, body part, technique, nearest opposing outfield defender distance, and goalkeeper depth. Each of four coverage groups (opposing outfield players, teammates, goalkeeper, and their union) contributes one whole-goal fraction in B, three segment fractions in C, and all four fractions in D. This gives **10, 18, and 22 inputs** respectively before one-hot encoding. Overlapping silhouettes count once within each union.

Whole-goal coverage is an angular-width-weighted average of the three fractions. The physical thirds can subtend different angles from the shooter's position. Giving the aggregate directly may simplify the relationship a model must learn, especially for shallow trees. The segment fractions may describe where the opening is, including whether the goalkeeper or an outfield player covers the near post. They can also add redundancy and sensitivity to uncertain player coordinates. A shooter may be able to exploit whichever part of the goal is open. These are hypotheses. Validation scores alone cannot establish the cause of a difference.

**How to interpret the contrasts.** D minus B measures the incremental value of the thirds with total coverage available. D minus C measures the incremental value of making the totals explicit. Each variant selects its own lowest mean validation Brier score from identical settings, so each comparison includes the effects of tuning. Negative differences favor D. For small differences, consider the interval, calibration, training gap, and cost of additional features before selecting a final representation.

**Why placement weighting is deferred.** An alternative would weight each goal third using historical placement for similar shot distances and angles. Goals alone reflect finishing, previous defensive positioning, and goalkeeper saves. Rarely scored regions may be well defended. Saved attempts could expand the sample, but endpoint quality and blocked trajectories need an audit. Splitting roughly 9,000 open-play development goals across many location and angle groups also risks sparse estimates. An outcome-derived weighting scheme would need training-only estimates, cross-fitting within each training fold to prevent self-influence, and validation of smoothing choices. D uses existing shot-time geometry and leaves post-shot information out of the predictors.

**Reproduction.** Run `python3 -B scripts/train_development.py --combined` after the A–C random search. The follow-up adds 400 fits (four algorithms × 20 identical draws × five saved match folds). The original and combined searches together comprise 1,600 open-play fits and 300 free-kick fits. The original grid remains a separate sensitivity analysis. [D fold scores](results/combined-fold-scores.csv) · [D hyperparameter summary](results/combined-summary.csv) · [D calibration bins](results/combined-calibration.csv)

#### Results of the combined-coverage experiment

The 400 fits used the same 86,549 open-play validation shots, labels, match folds and sampled configurations as A–C. The reporting script verifies those pairings. The table compares separately selected settings. The last two columns count the configurations where D scored lower when both representations used exactly the same settings. Those configurations share data and are correlated, so the counts describe sensitivity across the search. [Matched settings](results/matched-settings.csv) · [Selected models](results/selected-models.csv) · [Paired intervals](results/paired-changes.csv)

| Algorithm | D training Brier | D validation Brier | D minus B (95% interval) | D beats B | D beats C |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic regression | 0.076005 | 0.076098 | −0.000006 [−0.000034, +0.000023] | 17/20 | 20/20 |
| Decision tree | 0.075498 | 0.077911 | +0.000103 [+0.000005, +0.000201] | 2/20 | 17/20 |
| Random forest | 0.064808 | 0.075934 | +0.000416 [+0.000293, +0.000544] | 0/20 | 5/20 |
| XGBoost | 0.073722 | 0.075417 | +0.000025 [−0.000040, +0.000092] | 4/20 | 18/20 |

**Interpretation.** Returning the totals to C improved the selected logistic and decision tree scores, with their D minus C intervals entirely below zero. For XGBoost the D minus C difference was −0.000043 [−0.000202, +0.000113]. Compared with B, the selected logistic gain was tiny, and the tree and forest deteriorated. Both B and D selected XGBoost depth 2, 246 rounds and rate 0.15727. D slightly reduced training error while its validation gap grew from 0.001539 to 0.001695. The interval for D minus B includes zero. B remains the recommended open-play candidate because it achieved the lowest observed validation score with twelve fewer inputs. The final selection is documented below. Differences use unrounded scores and the intervals are exploratory.

### Same-shot comparison with published StatsBomb xG

[Rebuild this comparison](scripts/benchmark_development.py) after the random search. Across 86,549 complete open-play development shots from 3,600 matches, 8,974 goals were scored. Join the ordinary event field `shot.statsbomb_xg` to the saved B predictions by shot ID for benchmarking only. All 86,549 shots had a provider value. The constant reference uses each fold's training conversion rate. Brier scores average the five fold means equally. The totals sum predicted probabilities across individual shots.

| Estimate | Mean Brier | Total xG |
| --- | ---: | ---: |
| Training-fold conversion rate | 0.092931 | 8,973.7 |
| Decision tree B | 0.077808 | 8,966.6 |
| Logistic regression B | 0.076104 | 8,981.5 |
| Random forest B | 0.075518 | 8,987.2 |
| StatsBomb published xG | 0.075415 | 8,569.0 |
| XGBoost B | 0.075391 | 8,961.8 |

XGBoost B reduced mean Brier by 18.87% relative to the fold-specific constant. Its Brier difference from StatsBomb was −0.000024 (95% paired match-bootstrap interval −0.000314 to +0.000262). Its difference from the forest was −0.000127 (−0.000303 to +0.000048). Both intervals include zero. The provider's training history on these matches is unknown, and the project selected settings on these folds. Treat this comparison as exploratory. The constant estimate illustrates why an accurate total can coexist with weak shot-level predictions. Inspect [calibration by probability band](results/random-calibration.csv) for local discrepancies.

### Guide to figures and tables

Run `python3 -B scripts/report_development.py` after the random search and D follow-up. The figures and CSV files below cover development data. In the paired comparisons, a negative change favors the second configuration being introduced. For example, B minus A below zero means whole-goal features improved on the baseline.

| Question for the report | Figure | Supporting table |
| --- | --- | --- |
| Which model has the smallest validation error? | [Open play and direct free kicks](results/model-comparisons.png) | [Chosen settings, scores and intervals](results/selected-models.csv) |
| How large is each feature improvement? | [Paired differences](results/paired-changes.png) | [Changes with 95% intervals](results/paired-changes.csv) |
| Do the predicted probabilities align with observed goal rates? | [B](results/calibration.png) and [D](results/combined-calibration.png) | [A–C and free kicks](results/random-calibration.csv) · [D](results/combined-calibration.csv) |
| How much does each configuration fit its training data? | [Training vs. validation](results/random-search.png) | [A–C and free kicks](results/random-summary.csv) · [D](results/combined-summary.csv) |
| How do learning rate, depth and rounds interact? | [XGBoost configurations](results/learning-rate.png) | [A–C and free kicks](results/random-fold-scores.csv) · [D](results/combined-fold-scores.csv) |
| Can a more flexible model overfit? | [Controlled comparisons](results/overfitting-checks.png) | [Grid results](results/sensitivity-summary.csv) |

For 95% percentile intervals, draw 2,000 bootstrap samples of matches with replacement inside each validation fold, using seed 522. Each sampled match contributes all of its eligible shots. Share the same draws across models within a shot type and compute differences within each replicate. Average the five fold scores with equal weight. These intervals describe variation across matches conditional on the fitted out-of-fold predictions. They exclude uncertainty from retraining and selecting hyperparameters. The training-versus-validation grid figure shows fold standard deviations separately.

### XGBoost B sensitivity check

Depth 2 won at the lower limit of the original search. We checked depth 1 because each tree then splits on just one input. These trees can learn nonlinear effects that add on the log-odds scale. Depth 2 also lets a split on one input depend on another. We checked the exact upper limits for learning rate (0.20) and rounds (350) and went beyond both to see whether validation performance was still improving.

We changed one parameter at a time from depth 2, learning rate 0.15726689820313938 and 246 rounds. The [script](scripts/xgboost_sensitivity.py) reused the five original reference scores and ran 20 alternatives on the same five match folds (100 new fits, 86,549 development shots). Each fit completed its specified rounds. The rate sweep therefore describes performance at 246 rounds. A slower rate may need more rounds, and this experiment cannot resolve that interaction.

| Parameter | Values checked, including reference | Lowest mean validation Brier |
| --- | --- | --- |
| Depth | 1, 2, 3, 4, 5 | 0.075391 at 2 |
| Learning rate | 0.01, 0.025, 0.05, 0.10, reference, 0.20, 0.25, 0.30 | 0.075391 at the reference |
| Rounds | 50, 100, 150, 200, 246, 300, 350, 400, 500, 750 | 0.075366 at 400 |

Depth 1 scored 0.075844 and lost to depth 2 in all five folds. Depths 3–5 also lost in every fold as training error fell, consistent with overfitting. The rate of 0.20 scored 0.075421 and higher rates gave no improvement. At 350 rounds Brier reached 0.075373. At 400 the improvement over 246 was only 0.000025 across the five folds, with three improving and two worsening. The mean validation minus training gap grew from 0.001539 to 0.002050. At 500 and 750 rounds validation Brier exceeded the reference.

**Final decision.** The equal-budget comparison retains 246 rounds. Only B received this follow-up after we saw the results. The small gain at 400 may reflect selection on these same folds. The team chose 400 rounds for final inference before opening the holdout.

Run `python3 -B scripts/xgboost_sensitivity.py` after the random search. See the [training and validation curves](results/xgboost-b-sensitivity.png), [summary table](results/xgboost-b-sensitivity.csv) and [paired fold scores](results/xgboost-b-folds.csv). Negative changes indicate lower validation Brier than the reference.

## Held-out evaluation

**Selection before testing.** The team chose XGBoost B at depth 2, rate 0.15726689820313938 and 400 rounds because this gave the lowest mean Brier in the follow-up (0.075366). Keep 246 rounds in the equal-budget development table. The holdout evaluates the chosen model and cannot establish whether 400 beats 246. The [saved settings](results/heldout-plan.json) include the development winner for each other algorithm, XGBoost A as a baseline, the lowest-Brier free-kick specialist (geometry) and the pooled logistic comparator. No test results guided tuning.

We fit preprocessing and models on 3,600 development matches with seed 522. The specialists used 86,549 open-play shots or 4,065 direct free kicks. The pooled fit used both. Each comparison uses the same complete cases within shot type. Constants use development conversion rates. Provider estimates were joined by event ID for comparison only. Penalties and rare types are excluded.

| Shot type and model | Test Brier | Log loss | Total xG | Goals |
| --- | ---: | ---: | ---: | ---: |
| Open play · XGBoost B | 0.076071 | 0.265326 | 1,594.6 | 1,597 |
| Open play · XGBoost A | 0.080896 | 0.281153 | 1,601.1 | 1,597 |
| Open play · Random forest B | 0.075970 | 0.264920 | 1,594.3 | 1,597 |
| Open play · Logistic D | 0.076303 | 0.266697 | 1,596.9 | 1,597 |
| Open play · Decision tree B | 0.077816 | 0.271577 | 1,585.6 | 1,597 |
| Open play · StatsBomb | 0.075929 | 0.265447 | 1,523.4 | 1,597 |
| Free kicks · Geometry | 0.063838 | 0.248148 | 45.1 | 49 |
| Free kicks · Pooled | 0.064460 | 0.251286 | 45.0 | 49 |

**Open play.** Across 15,236 shots in 635 matches, XGBoost B reduced Brier by 5.96% relative to A. The paired difference was −0.004824 (95% interval −0.005910 to −0.003763). The comparison includes both the positioning inputs and the change in rounds, so use the matched 246-round development comparison to discuss the feature effect. Differences from the forest (+0.000101, −0.000308 to +0.000531) and StatsBomb (+0.000143, −0.000562 to +0.000845) remain uncertain. StatsBomb's training overlap is unknown. Keep the prespecified model for reporting.

**Calibration.** The aggregate error of 2.4 goals hides variation. Among 7,462 shots below 5% predicted probability, the model averaged 2.45% and 2.80% scored. For 2,414 shots in the 10–20% band, the figures were 14.25% and 14.21%. Only 22 shots entered the highest band. Interpret sparse bins cautiously.

**Direct free kicks.** Across 707 shots in 406 matches, geometry minus pooled was −0.000622 (−0.001599 to +0.000421). With 49 goals, evidence for a specialist advantage remains limited.

**Uncertainty and reproduction.** We resampled 635 matches with replacement 5,000 times using seed 522, preserving all shots and predictions together. Intervals use the 2.5th and 97.5th percentiles conditional on the fitted models. Calibration splits the lowest decile at 5% for extra resolution and omits empty bins. These intervals describe test sampling variability and exclude retraining variability. The [evaluation script](scripts/evaluate_holdout.py) saves pipelines locally in `data/derived/final-models/` and refuses to overwrite [predictions](results/heldout-predictions.csv.gz). Run `python3 -B scripts/report_holdout.py` to regenerate [scores](results/heldout-scores.csv), [paired differences](results/heldout-paired.csv), [calibration](results/heldout-calibration.csv) and the [figure](results/heldout-results.png) from saved predictions. Treat this holdout as used.

### Calibration uncertainty and cancellation

We investigated this question after seeing the open-play test results. The [audit](scripts/calibration_audit.py) holds the fitted models fixed and measures summed xG minus goals. A negative gap means underprediction. We resampled 635 whole matches with replacement 50,000 times (seed 522), using identical match draws across models and recomputing both predicted and observed totals. Individual 95% intervals use bootstrap percentiles.

Since the 10–30% band caught our attention after inspection, we also checked every contiguous grouping of the original 11 bins for four models (66 ranges each, 264 comparisons). For each resample we took the largest absolute change from the observed gap divided by its bootstrap standard error across these comparisons. Its 95th percentile sets the multiplier for approximate simultaneous intervals. This accounts for searching these ranges, subject to match independence and adequate samples. Sparse ranges are less reliable. See the [simultaneous bootstrap method, Appendix B.1.4](https://fontaine618.github.io/publication/fontaine-statistical-2024/fontaine-statistical-2024.pdf#page=117).

| Model | Overall gap (individual 95% interval) | Gap for 10–30% shots (simultaneous 95% interval) |
| --- | ---: | ---: |
| StatsBomb | −73.6 [−140.8, −6.8] | −82.5 [−159.0, −6.0] |
| XGBoost B | −2.4 [−69.1, +64.1] | +14.0 [−61.8, +89.7] |
| Forest B | −2.7 [−69.9, +64.2] | +4.9 [−72.2, +82.0] |
| Logistic D | −0.1 [−67.3, +67.0] | −3.5 [−85.3, +78.3] |

Only StatsBomb's 10–30% range excluded zero after adjustment. It assigned 537.5 xG to 3,231 shots that yielded 620 goals. Outside that range it overpredicted by 8.9 goals. Its overall simultaneous interval includes zero. Each model defines its own bins, so this analysis cannot establish superiority on identical shots. The result is exploratory and remains specific to this match mix.

**Why logistic regression came so close.** With an unpenalized intercept, the derivative of summed logistic loss with respect to the intercept is the sum of fitted probabilities minus goals. At a finite optimum it vanishes on training data. Our [liblinear configuration](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html) penalizes the intercept too. The saved fit predicted 8,978.1 goals for 8,974 training goals. The split used competition and season without balancing outcomes. On the holdout, applying the training conversion rate alone predicts 1,579.77 goals. Accounting for the actual mix of shot features adds 17.12 xG, almost exactly closing the 17.23-goal gap. There was no constraint forcing that last decimal.

The five validation folds had signed errors of +47.8, +15.1, −45.7, −55.9 and +45.2 goals. The holdout bootstrap median absolute error was 23.0 goals and 112 of 50,000 draws came within the observed 0.1032-goal margin. This describes sensitivity to resampling these matches. It is neither a p-value nor a forecast of performance on new matches. All 11 individual logistic bin intervals included zero. The three project models' resampled total errors correlated above 0.98, so their close totals provide little independent replication.

Run `python3 -B scripts/calibration_audit.py` with the local fitted pipeline and development outputs. [Figure](results/calibration-gaps.png) · [All ranges](results/calibration-gaps.csv) · [Logistic totals](results/logistic-totals.csv)

## Feature importance

We used [permutation importance](https://scikit-learn.org/stable/modules/permutation_importance.html) to ask which inputs the fitted XGBoost B and random forest B relied on. This exploratory analysis used the same 15,236 open-play shots in the 635 test matches. We verified the saved probabilities before shuffling. The models, features and selection decisions stayed fixed.

For each input, shuffle its values across shots and subtract the original Brier score from the new score. Larger increases indicate greater reliance. Move all one-hot columns for a categorical input together. For each group, move its columns together using the same donor shot. Both models share 20 permutations per input or group, using seed 522. Average the changes per shot, then resample entire matches together 5,000 times. The pointwise 95% percentile intervals describe match sampling conditional on these models and shuffles. Shuffle standard deviations are separate. The paired contrasts use the same matches for both inputs. These exploratory comparisons have no multiple-testing correction.

| Inputs shuffled | XGBoost B increase [95% CI] | Random forest B increase [95% CI] |
| --- | ---: | ---: |
| Distance and angle | 0.033842 [0.032162, 0.035528] | 0.025190 [0.023749, 0.026635] |
| All six positioning inputs | 0.011141 [0.010015, 0.012355] | 0.011563 [0.010473, 0.012729] |
| Four coverage fractions together | 0.005571 [0.004738, 0.006447] | 0.006998 [0.006104, 0.007935] |
| Body part and technique | 0.004273 [0.003611, 0.004923] | 0.002942 [0.002392, 0.003492] |

**Interpretation.** Angle ranked first among individual inputs, followed by distance. Keeper depth exceeded keeper coverage by 0.002240 [0.001596, 0.002881] in XGBoost and 0.001120 [0.000731, 0.001517] in the forest. Defender coverage minus nearest defender distance was +0.000082 [−0.000468, +0.000642] and +0.000221 [−0.000183, +0.000635], respectively. Neither model clearly favored one of those two measures. Teammate coverage alone had an interval spanning zero in both models.

Coverage is a subset of positioning. Combined coverage also shares information with the three player groups. Do not add importance scores. Correlation can mask reliance on a single input, and shuffling can introduce impossible combinations of position and geometry. For example, the union can become smaller than a component. Importance measures sensitivity of a fixed model. Use the matched development A–B comparison for evidence of predictive gains after fitting. These results cannot establish causes or the direction of a feature's effect.

[Importance plot](results/importance.png) · [Summary](results/importance.csv) · [Paired contrasts](results/importance-contrasts.csv) · [Repeat scores](results/importance-repeats.csv) · [Per-match sums](results/importance-matches.csv) · [Settings](results/importance-plan.json)

Run `python3 -B scripts/feature_importance.py` with the original local pipelines, shot table and saved predictions. To redraw from the summary alone, run `python3 -B -c "import sys; sys.path.insert(0, 'scripts'); import feature_importance as f; f.plot()"` from the project root.

## Report files

[Report index](results/report-index.json) maps all twelve Matplotlib figures to their input files and lists table fields, row counts and data checksums. Each figure has a PNG and scalable SVG. Captions belong in the report. Use the [synthetic geometry diagram](results/coverage-example.svg) to illustrate projected player disks and overlapping angular intervals, with [coordinates and computed values](results/coverage-example.json). Rebuild it with `python3 -B scripts/coverage_example.py`.

The main comparison, held-out results and importance plots include confidence intervals. The development calibration charts display bins with at least 30 observations. The random-search and learning-rate plots describe configurations, the controlled grid shows fold standard deviations, and the XGBoost B sensitivity plot shows the five folds and mean change. These are diagnostic charts. Use the interval-bearing figures and tables for inferential claims. In the held-out calibration panels, counts by bin are in [the table](results/heldout-calibration.csv).

Run `python scripts/package_report.py` to validate files and create the writing archive. Use `--include-context` only for a local handoff with the course PDFs and instructor response available. The archive contains the report data, figures, held-out predictions, scripts and requirements. Local pipelines, raw and derived shot data and large development prediction files stay outside it. After intentional changes to reference data, review them before using `--refresh-index` to update the checksums.

## Report handoff

- **Scope and rationale.** Use the shot-time comparison in this README as the project design. Prior-event inputs were explored during planning. The research focus narrowed to the conditions at the shot so the model can describe the chances players faced when evaluating finishing. The historical data audit still records prior-event coverage. In the instructor feedback file, use the instructor's response for context.
- **What is already measured.** The shot counts, complete-case counts, position coverage, visibility cross-check, saved splits, and feature validation come from the pinned release. The penalty conversion rate is descriptive. Read the [progress tracker](progress%20tracker.md) alongside the [validation report](results/shot-feature-validation.json) for evidence and remaining report requirements.
- **Reporting choices.** Use the equal-budget random search for the principal development comparison. The three-configuration screen is historical and the expanded grid supports sensitivity analysis. The search and diagnostics are documented above. Use the fixed 400-round model for held-out results. Exclude rare types from performance claims. The project briefs differ on submission format. The tracker records both instructions and the repetition requirement.
- **How to frame the contribution.** Cite StatsBomb for prior work on projected obstruction and keeper positioning. Our research question is whether coverage by player group and part of the goal adds predictive value under matched comparisons, alongside pressure and keeper depth. Describe the disk as a 2D approximation and the ordinary frames as incomplete records of player positions.

## Project status

Training, held-out evaluation and the exploratory analyses are complete. The [progress tracker](progress%20tracker.md) records the experiment history and remaining report requirements. See the [partner guide](REPORT%20HANDOFF.md) for the course format, lecture coverage and repetition questions.

## Local context

- [Final project slide deck](context/2026%20-%20SYDE%20522%20-%20AI%20-%20Final%20Project.pdf)
- [Detailed report brief](context/2026%20-%20SYDE%20522%20-%20Final%20Project.pdf)
- [Instructor feedback](context/teacher_feedback.txt) (see the RESPONSE section)
- [xG research notes](context/XG%20Research.pdf)

The context files are local to this workspace and excluded by `.gitignore`.
