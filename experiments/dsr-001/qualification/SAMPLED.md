# Learning the inputs to a compositional solver

January 1, 2027. GCL-DSR-001 exploratory evidence. Protocol b0a6e991b7d98f666e5b688015dcd8682e1f24a4 on GSD base 8a1176c6942297feef8a7d60926197c97016a61b. No terminal evaluation. The first experiment followed the protocol. The expanded basis was devised after seeing the nine failures. All measurements use the same development cases. Replicates change only the samples used for fitting.

## Can partial observations replace the complete tables?

Each map is separately identified. The estimator receives sampled input and output pairs. Per output it minimizes disagreement over affine functions of the three inputs modulo four, optionally adding a scaled indicator of equality between two inputs. Sampled labels override predictions. The solver then composes all ordered pairs, discards duplicate functions, filters on four examples and votes on sixteen fresh inputs per task. Empty sets score zero. Nearest retrieves one estimated training map without composition. Pair fidelity compares matched ordered pairs over all 64 inputs before deduplication. Coverage asks whether the entire target table occurs in the estimated pair library.

| Examples per map | Unseen training accuracy | Pair fidelity | Coverage | Nearest | Vote | Vote range |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 65.38 | 46.90 | 25.53 | 25.73 | 37.29 | 34.96–38.92 |
| 8 | 94.03 | 89.88 | 70.30 | 30.55 | 74.71 | 72.90–77.36 |
| 16 | 96.89 | 95.39 | 76.72 | 30.66 | 79.74 | 78.01–80.52 |
| 32 | 97.30 | 97.32 | 76.72 | 30.72 | 82.06 | 80.97–82.96 |

All entries are percentages. Means over five paired samples, 1,598 tasks. At 16 examples memory plus identity fallback achieved 0.53% after composition, and the affine-only estimator achieved 49.20%. Complete tables yield 90.02%. More accurate individual predictions alone can leave entire functions missing. At 32 examples 5.37% of development tasks have exactly one surviving function and that function is wrong somewhere on the full domain.

## Why 72 of 81?

An exhaustive membership test before sample overrides finds nine training maps with an output missing from the fitted family. For example, incrementing a before testing equality with b changes the condition to (a+1) mod 4 = b. Four cases involve an increment, three involve addition, and two involve an earlier conditional. See transformed.json for the exhaustive list. Sample overrides can in principle repair exceptions, so 72 is an observed plateau and a pure basis coverage count, not a bound on every patched estimator.

We added candidate tests after a single coordinate increment, addition or conditional increment. All 81 functions are expressible. Keeping samples, selection and solver fixed, exact map counts out of 81 were [74,75,78,76,76] at eight observations, [81,81,80,81,81] at sixteen and all 81 at thirty-two. The respective mean vote accuracies were 85.29%, 89.81% and 90.02%. This is strong benchmark-specific evidence that knowing which intermediate quantities to compare matters. We supplied the operations and search procedure. No autonomous discovery of them has been demonstrated.

## Where it breaks

On the first 256 distinct depth-five functions in grammar order outside the true pair library, even the complete-table solver abstains on 169 tasks and scores 850/4096 (20.75%). On 61 tasks exactly one function survives and it is necessarily different from the true function. Of 1,113 unanimous query predictions, 343 are wrong. The 32-example expanded estimator reproduces this behavior. Cases share generator biases. This is a stress test only. A reliable solver must test whether its rule class is adequate.

## Replay and decision

Run from this directory with NumPy and Python. Run python3 -B sampled.py and python3 -B transformed.py and compare stdout with their JSON files. Run python3 report_sampled.py for the original estimator summaries and python3 -B -m unittest for local checks. Source and counts were generated on the workspace CPU. CHAD was unavailable. No retained neural scores or external compute required.

The original neural qualification remains unchanged. Next test automatic selection of intermediate predicates on new operations with a locked sample and search budget. Include an explicit unknown-class control. Preserve the three separate questions of fitting a map, composing fitted maps and discovering the composition machinery.
