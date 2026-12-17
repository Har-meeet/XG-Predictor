# Design Decisions and Experimental Rationale

**Research question.** How much do recorded player positions improve shot-time expected goals (xG), and does knowing which part of the goal is covered add information beyond total coverage?

**Main finding.** Adding pressure, goalkeeper depth and whole-goal coverage improved validation Brier for all four algorithms. With XGBoost, making the location of coverage explicit through thirds gave no clear further improvement. This supports a compact representation for these data. It leaves open whether more precise player tracking would change that conclusion.

This is a retrospective account for the report writer. The original comparisons were A–C. D, the focused XGBoost sweep and the detailed calibration investigation arose after reviewing earlier results. The [writing guide](REPORT%20HANDOFF.md) places these findings in the paper. The [README](README.md) contains extraction details, settings and reproduction instructions.

## Research influences

The [research notes](context/XG%20Research.pdf) identify the following precedents. Cite the original sources for their methods. The specific experiments, feature groupings and numerical settings below are project choices.

| Source from the notes | What it contributed to our thinking | Decision in this project |
| --- | --- | --- |
| [Hudl StatsBomb, Upgrading Expected Goals](https://www.hudl.com/blog/upgrading-expected-goals) | Gradient-boosted trees and representations of goalkeeper and blocker positioning. | Implement our own angular projection from ordinary shot freeze frames. Use published StatsBomb xG only as a benchmark. |
| [KU Leuven, feature representation](https://dtai.cs.kuleuven.be/sports/blog/illustrating-the-interplay-between-features-and-models-in-xg/) and [data availability](https://dtai.cs.kuleuven.be/sports/blog/how-data-availability-affects-the-ability-to-learn-good-xg-models/) | Model performance depends on location encoding. The open-play study compares logistic and boosted probability models using Brier and excludes free kicks and penalties. | Compare representations on identical shots. Design our own separate free-kick comparison and descriptive penalty estimate. |
| [MoneyPuck, expected goals methodology](https://moneypuck.com/about.htm) | Gradient boosting with features describing the preceding event, its location and timing. | Audit prior-event availability, then restrict the model to conditions at the shot. Adding buildup would change the information used to assess finishing opportunities. |
| [Evolving-Hockey, NHL expected goals](https://evolving-hockey.com/blog/a-new-expected-goals-model-for-predicting-goals-in-the-nhl/) | Separate XGBoost models for different manpower and empty-net situations. | Consider whether distinct shot mechanisms merit separate treatment in soccer. Exclude score, clock and game state. |
| [Hockey Alchemy, methodology](https://www.hockeyalchemy.com/methodology) and [model revision](https://www.hockeyalchemy.com/blog/how-we-rebuilt-our-expected-goals-model) | Situation-specific XGBoost models and power-play timing illustrate how context changes chance quality. | The notes also raised spatial danger zones. Our segmentation describes openings across the target, whereas rink zones describe the shot origin. We kept continuous distance and angle. |

The hockey examples are cross-sport motivations. Use the two soccer research groups above and [Anzer and Bauer (2021), synchronized positional and event data](https://doi.org/10.3389/fspor.2021.624475) as direct soccer comparisons. The project contribution is the implementation and controlled comparison of player groups and target segments. Projected obstruction already has published precedent.

## Why these shots and inputs

**Target and sample.** Estimate the probability of a goal for an observed shot. Goals receive 1 and every other eligible outcome receives 0. Exclude shootouts. Keep the natural distribution so predicted probabilities reflect the observed mix of chances. Sampling equal numbers from provider xG bands would change that mix and make the provider part of the sampling design. Exclude player identity, the shot endpoint and outcomes from the inputs. Goals minus summed xG is a descriptive finishing comparison, sensitive to shot volume and unmeasured difficulty.

**Data quality.** Ordinary freeze frames offer broad coverage, while 360 visible areas support a separate [visibility check](results/visible-shot-context-audit.json). A recorded zero means no observed obstruction. Missing players can still matter. Complete-case filtering excluded 126 of 101,911 open-play shots and one of 4,773 free kicks. Apply it to the union of candidate inputs so every feature set sees the same shots. This sacrifices a few usable baseline rows and cannot eliminate selection bias.

### The four feature sets

Counts refer to inputs before one-hot encoding. The two categorical variables can each expand to several columns. Fit the encoder and numeric standardization inside each training fold. Scaling keeps units from determining regularization strength in logistic regression. The shared preprocessing also gives trees consistent inputs. The [instructor response](context/teacher_feedback.txt) emphasized representation and scaling.

| Set | Inputs | Hypothesis and comparison |
| --- | --- | --- |
| **A · 4** | Distance, goal angle, body part and technique | Distance and angle describe range and visible opening. Body part and technique distinguish execution conditions, such as a header versus a footed shot. A establishes how much we can explain without other players. |
| **B · 10** | A plus nearest defender distance, keeper depth and four whole-goal fractions | Shots from identical locations can face different pressure and shooting lanes. B versus A tests the six positional inputs together. |
| **C · 18** | A plus the same pressure and depth, with 12 segment fractions replacing the four totals | Two shots can have 40% of the goal covered while one leaves the near post open and the other leaves the far post open. C tests whether the model benefits from that distinction when given the finer representation alone. |
| **D · 22** | All B inputs plus C's 12 fractions | C changed both detail and access to totals. D versus B isolates the addition of thirds. D versus C tests the value of supplying totals explicitly. |

**Why thirds?** Near post, middle and far post are interpretable from either side of the pitch. Three equal physical sections preserve a central region and keep the number of features manageable. We chose this resolution for interpretability. We did not optimize the number of segments. An angled view gives the sections unequal angular widths, so recovering whole-goal coverage requires a weighted average. A shallow tree may find the aggregate easier to use directly.

**Why distinguish players?** A keeper can use their hands, a defender may deliberately block, and a teammate can obstruct or move away. Separate fractions let the model learn different associations. The fourth fraction is the union of all three groups. Overlapping silhouettes cover the same lane only once. See the [synthetic diagram](results/coverage-example.svg). Each player is approximated by a 41.1 cm diameter disk using [NHANES III, Table 21](https://stacks.cdc.gov/view/cdc/5301/cdc_5301_DS1.pdf). A population-average shoulder width cannot capture individual reach, stance, motion or ball height.

**Why pressure and depth too?** A defender behind the shooter can contest a strike without covering any goal angle. A close defender in front may contribute to both features. Continuous nearest-defender distance avoids an arbitrary pressure cutoff. Keeper depth distinguishes keepers with similar projected coverage who stand at different distances from the line. Advancing could narrow the shooting angle or invite a chip. We did not separately test chip opportunities.

**Why leave placement weighting out?** Learning weights from where goals went in would mix opportunity, shot execution and saves. Sparse distance-by-angle groups would also produce unstable weights. A valid follow-up would require training-only estimation. D directly tested whether spatial detail helped with totals available, using shot-time information throughout.

## Architecture sources and choices

The research notes list gradient boosting and XGBoost. They represent one experimental family here. The [instructor feedback](context/teacher_feedback.txt) motivated the single tree and forest. The references below explain the model families. Our [training code](scripts/train_development.py) and [saved settings](results/heldout-plan.json) establish the actual configurations.

| Architecture and foundational source | Why it was useful | What we varied and why |
| --- | --- | --- |
| Logistic regression · [Cox (1958), The Regression Analysis of Binary Sequences](https://academic.oup.com/jrsssb/article/20/2/215/7027376) | A transparent baseline with additive effects on log odds tests whether engineered inputs work without learned interactions. | Inverse penalty strength controls shrinkage. L1 can suppress redundant inputs and L2 can distribute weight among correlated features. |
| Decision tree · [Breiman et al. (1984), Classification and Regression Trees](https://www.routledge.com/Classification-and-Regression-Trees/Breiman/p/book/9781315139470) | A single tree can condition a split on earlier decisions and estimate probabilities from leaf goal rates. | Depth controls complexity, minimum leaf size protects against unstable small samples, and Gini versus entropy changes split selection. |
| Random forest · [Breiman (2001), Random Forests](https://doi.org/10.1023/A:1010933404324) | Bootstrap samples and random feature subsets diversify trees. Averaging predicted goal probabilities can reduce variance. Our xG output uses the mean probability across trees. | Depth and leaf size control individual trees. Tree count trades averaging stability against computation. We kept the square-root feature rule. |
| XGBoost · [Friedman (2001), Greedy Function Approximation](https://doi.org/10.1214/aos/1013203451) and [Chen and Guestrin (2016), XGBoost](https://doi.org/10.1145/2939672.2939785) | Successive trees update the running log odds to reduce binary logistic loss. A split on keeper depth can depend on shot distance. | Depth controls interactions. Learning rate scales each update and rounds determine how many updates accumulate. Small rates may need more rounds. |

## How the evidence changed our decisions

1. **Protect the comparison.** Split by match, with 3,600 development matches and 635 held out. Use five match-grouped folds. Sharing configurations and validation shots reduces avoidable differences between feature sets. Following [Bergstra and Bengio (2012)](https://jmlr.org/papers/v13/bergstra12a.html), use random search to explore several dimensions. Twenty draws per algorithm and representation were a compute choice. The [controlled grid](results/overfitting-checks.png) illustrates how training and validation can diverge.
2. **Select on probabilities.** Mean Brier squares each shot's probability error before averaging. It rewards accurate probabilities even when goals are uncommon. Use log loss to highlight confident mistakes and calibration to compare expected and observed conversion. A near-perfect aggregate goal total can hide offsetting errors.
3. **Assess the initial hypothesis.** All four B minus A validation intervals fell below zero. XGBoost A and B selected identical settings, including 246 rounds. B minus A was −0.004988 (95% interval −0.005412 to −0.004576). C minus B was +0.000068 (−0.000092 to +0.000242). The positional bundle helped. Whether segmentation helped remained unresolved. [Paired development results](results/paired-changes.csv)
4. **Test D and stop tuning.** XGBoost D minus B was +0.000025 (−0.000040 to +0.000092). B retained the lowest validation Brier with 12 fewer inputs. A [follow-up sweep](results/xgboost-b-sensitivity.csv) checked depth 1 and expanded the rate and round limits. Depth 2 and rate 0.15727 held up. The team chose 400 rounds before testing because it minimized validation Brier, improving by only 0.000025 over 246. Keep 246 in the original fair-budget comparison. The test cannot isolate the benefit of those extra rounds.
5. **Interpret the holdout.** On 15,236 open-play shots, XGBoost B scored 0.076071. Forest B scored 0.075970. The [paired interval](results/heldout-paired.csv) for the difference included zero. Retain the validation-selected model. StatsBomb's training overlap is unknown. These results do not establish equivalence or generalization to future seasons.
6. **Explain the fitted models.** [Permutation importance](results/importance.csv) ranked shot angle first for both ensembles. Keeper depth exceeded keeper coverage in both. [Paired contrasts](results/importance-contrasts.csv) left defender coverage versus proximity unresolved. Correlated inputs and implausible shuffled combinations limit interpretation. This post-test analysis informed discussion only.

### Why separate free kicks and penalties?

Direct free kicks involve a set ball and often a wall. We restricted the smaller branch to logistic regression to keep the report focused. Geometry alone led development. On 707 test free kicks, geometry minus pooled Brier was −0.000622 (95% interval −0.001599 to +0.000421). The specialist advantage remains uncertain. Penalties have a nearly fixed location and recorded keeper depth for only 127 of 1,194 attempts. We used 913 goals divided by 1,194 attempts as a shared descriptive probability. Since all penalty outcomes contributed, exclude penalties from held-out performance claims.

For numerical claims, use the [score table](results/heldout-scores.csv) and [uncertainty methods](README.md#held-out-evaluation). Match resampling preserves dependence among shots within a game. The intervals condition on fitted models and exclude retraining and selection variability.
