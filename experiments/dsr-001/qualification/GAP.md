# Which machinery closes the DSR gap?

January 1, 2027. Exploratory development diagnostic, source schedule 09f13f35a92c7a64a97f706af989c5090edc809b, based on 00f67e355583fc8c5cb4e5c32353dda3f2e48d64. The 1,500-update rerun reproduces the earlier aggregate counts, including scrambled controls. The original weights were unavailable. The paired measurements below use the new run only.

## Result

For each of 1,598 tasks use the same four examples and 16 disjoint queries. Starting with 81 training transformations, form 3,267 distinct ordered-pair compositions. Keep every function agreeing with all four examples. The benchmark guarantees that the true map survives. For each query, write F for the set of triples predicted by these surviving functions.

| Procedure | Exact accuracy |
|---|---:|
| First nearest training map | 31.05% |
| Vote over nearest training maps | 30.59% |
| Training maps padded to 3,267 with random permutations, nearest vote | 21.76% |
| First consistent composition in lexicographic table order | 88.68% |
| Vote over consistent compositions | 90.02% |
| Fit each coordinate separately using the composition bank (additional exploratory control) | 79.68% |
| Transformer at 1,500 updates | 32.79% |
| Same scores maximized over F | 88.31% |
| Transformer at 3,000 updates | 35.69% |
| Later scores maximized over F | 88.35% |

The constrained decoder selects the triple in F with the largest sum of the three frozen coordinate logits. It supplies an external solver. It recovers 14,195 of the 14,631 net correct-answer difference to voting. This ratio measures sufficiency of an intervention on this benchmark. It cannot identify an internal circuit. Among 17,183 original rerun errors, 15,596 lie outside F. On 19,248 queries F contains one answer. These alone account for 12,461 errors the vote corrects with no ranking decision. On the other 6,320 queries constrained neural choice gets 3,332 right versus 3,426 for first and 3,768 for voting. No neural ranking advantage appears here.

In 870 tasks exactly one function survives. Raw accuracy there is 3,985/13,920 (28.63%). Ambiguity cannot explain these failures. Jointly imposing the three output constraints contributes useful information relative to separate coordinate fitting, though the latter also changes voting. The random bank controls count only. Library coverage, access to complete training tables and externally supplied composition remain coupled. A precomputed bank gives identical predictions without executing composition at inference.

Training-task accuracy rose to 78.47% at 3,000 updates, still below the existing 80% criterion. One seed, no timing parity, no terminal test, no developmental benefit claim. Next isolate discovery of the bank from use of it by replacing the supplied tables with estimates from sampled training observations and measuring true-map survival, singleton coverage and accuracy separately. Include tasks outside pair closure with explicit abstention.

## Replay

On CHAD the two checkpoint files and score arrays live under ~/dsr-gap-01. Verify there with sha256sum -c using the absolute path to gap_results/SHA256SUMS. From this directory run python3 -B gap.py and compare to gap_results/counts.json. For a fresh training run use a separate home with an empty dsr-gap-01 directory and run gap_sequence.py on CUDA. GPU reproduction can vary. The extra coordinate control was added after launching training. Counts are descriptive for this finite suite.
