# Can errors reveal missing relationships?

Exploratory DSR study on the finite three-coordinate world. Protocol 296d24afe2e1acd3aa4045ddd874115ce6fc0fc7 preceded execution. Base 894a3c7c75789565fd4ba5486cefffb30039c6c2. CPU only. The terminal partition was excluded from scoring. Sample seeds vary the observations and search order within the same world. Ten draws of the same nine difficult functions do not constitute 90 independent discoveries.

## What happened

The learner fits 81 separately labelled maps. A failure on any of 16 observations triggers a search for two other fitted maps whose composition explains the examples. Donors must already fit their own 16 examples and pass eight more. Freeze them before search. The first pair matching all 16 target examples and eight further checks is accepted. Validation therefore participates in selection. Reserve 40 fresh inputs per map for scoring. No program strings or expanded predicate list enter selection. The designer supplies the original estimator, error trigger, sequential composition and consistency search.

An exhaustive representability audit identifies nine missing maps per draw. Across ten draws the trigger fired 86 times, all on those maps. All 86 accepted pairs used two fully accurate donors and reproduced the target on all 64 inputs. Shuffling donor outputs yielded zero matches. Five runs recovered all 81 maps. Four missed triggers and one further estimation error remained across the other five runs. The original estimator fit 96.79% of withheld inputs correctly, rising to 99.86% with repair.

For seed 701 a target increments the first coordinate then increments the third when the first two are equal. The learner found a first map swapping the last two coordinates and incrementing the first, followed by a second map swapping the last two and applying the conditional. The two swaps cancel because incrementing the first coordinate commutes with that swap. This is an exact functional factorization. Its syntax differs from the generating program.

## Downstream test

Use the same four examples and 16 queries for each of 1,598 development tasks. In every arm compose the estimated maps in pairs and vote among consistent transformations. Abstentions count as errors. Mean whole-output accuracy is 78.42% before repair and 89.65% after repair. Every seed improves. Target table coverage rises from 76.46% to 98.84%. A post hoc refit on all 24 observations without repair gets 78.66% and exactly 72 maps in each run. The gain survives this label-budget control. Search cost differs. Neither autonomy nor compute superiority follows.

The error trigger and prioritization have distinct roles. Both orders recovered all 86 under the cap. Checking failed examples first took 131,902 pair-state comparisons versus 131,868 for random order across searches. The cap is implemented by censoring first-success costs. Full trajectories were computed for both. Costs omit fitting, donor qualification, pair enumeration and downstream voting. No evidence that checking failures first saves work. No universal-search control for the cost of deciding when to search.

## When the diagnosis fails

On swapping two target output entries after triggering, 31 of 86 perturbations affected only unobserved inputs. All 31 induced false acceptance. The other 55 produced abstention. For uniform swaps the exact probability of missing both is (40 choose 2)/(64 choose 2), about 38.69%. If both entries lie outside the observed set, the learner receives identical evidence in the original and perturbed worlds. No deterministic rule using only those observations can distinguish them. The 256 out-of-class stress tasks remained weak at 20.79% versus 20.34% before repair. These are selected stress cases.

## Verification and next decision

From this directory run python3 -B relation.py and compare stdout with relation.json. Run python3 -B relation_report.py for the summary. Run python3 -B relation_check.py to reconstruct all selected functions with scalar indexing, verify the development counts, print seed 701 witnesses and regenerate relation_refit.json. The replay shares the estimator and task evaluator. Source names are decoded only during retrospective scoring.

Next compare budgeted disagreement queries against random fresh inputs under a specified alternative family. Include hidden exceptions that no current pair predicts. Pair disagreement alone cannot detect errors shared by every candidate. Preserve separate outcomes for successful repairs, false acceptance and abstention. No neural qualification change or scaling decision.
