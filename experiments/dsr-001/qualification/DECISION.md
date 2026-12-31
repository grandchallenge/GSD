# GCL-DSR-001 research disposition, 2026-12-31

**Status.** Instrumentation preserved. Developmental efficacy unresolved. The sequence learner missed one of three prespecified criteria. No comparative scale-up or representation study follows from this evidence.

## Why the pilot cannot decide transfer

On the original 2,304 query occurrences per tranche, by step 16, 98.35% and 97.96% had appeared as labelled adaptation targets. Including demonstration labels gives 100% in each. A target-only dictionary with identity fallback achieves 98.35% and 98.31%. These figures describe an available shortcut. The original neural scores do not show that the models used it. This is within-task reuse across episodes. Task identities remain distinct across splits. Further confounds include one-step versus four-step task persistence, selection bias in the correlation on the shortlist, a dense-model cost proxy and simultaneous changes to several factors. Historical results remain valid descriptions of their runs.

## Qualification 01

Source and criteria frozen at 143201870adaed74b97f5b0d6cc1b6eb426038dc, parent 7ceeeb76d1af6710da8c65d35d01a51665e7dbea. One ordinary-training seed on CHAD, local GPU only. The terminal partition was excluded from new measurements. Archived query reconstruction is retrospective. Execution log readback 2987261dbc474c3dbe4846dc8b5681c1 is a local CONTROL receipt. No independent scientific attestation.

| Criterion | Measured | Decision |
|---|---:|---|
| Training transformations, at least 80% | 945/1296 = 72.92% | Fail |
| Development, above 31.05% nearest training table | 8385/25568 = 32.79% | Pass |
| Pairing sensitivity, at least 10 percentage points | 31.04 points | Pass |

The 5,538,316-parameter learner uses the demonstrations. It has not demonstrated adequate mastery under this schedule. Its difference from the nearest control is descriptive. Queries within tasks are correlated. One seed cannot establish stability. The previous pilot used a different evaluation protocol and cannot serve as a size comparison.

**Additional diagnostic.** Composing training tables yields 3,267 distinct functions. Four examples uniquely identify the mapping in 54.44% of development tasks. Even under ambiguity, a vote gives 90.02% exact accuracy. This post-lock control has exhaustive training-table access. It does not change the original decision. It makes a strong case for a compositional benchmark track and a separate extrapolation track.

## Next bounded obligation

Use training-only learning curves to determine whether the ordinary learner can master all operation families. Compare a longer fixed schedule with a structured learner at a measured budget. Preserve optimizer state, RNG and weights. Require repeated qualification and challenge unseen-task controls before selection trials. Design a second generator with mappings provably outside the two-table closure, audit identifiability and isolate genuinely fresh evaluation tasks. Do not tune on the old terminal set. Keep claims on search cost, adaptability and abstraction separate.
