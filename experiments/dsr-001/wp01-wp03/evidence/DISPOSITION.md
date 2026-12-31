# Exploratory result disposition — 2026-12-31

All 6 unit tests passed. Both tranches completed 3 paired seeds each, 18 arms total, on the ChatGPT CPU workspace (Python 3.12.16, NumPy 2.3.5). No GitHub Actions research compute and no CHAD workload disruption. No external spending.

| Tranche | Adaptive mean exact accuracy AUC | Compute-matched fixed | Exposure-matched fixed | Adaptive / exposure counted work |
|---|---:|---:|---:|---:|
| Full intervention | 3.3312% | 5.2517% | 3.0056% | 71.5× |
| Cheap intervention | 5.4688% | 5.7509% | 5.5447% | 4.75× |

Full: paired differences versus compute matched are negative on all three seeds. Candidate proxy versus measured incremental exact accuracy Pearson r=-0.0782 (108 shortlisted candidates; correlated observations, selected sample, descriptive only); 50/108 candidate rewards positive. Cheap: mixed paired differences, mean lower than both controls. No evidence of practical benefit, no claim of statistically significant inferiority, and no general refutation of the methodology. Reported absolute accuracy remains very low. The original hypothesis survives only as an unverified research direction.

Full pilot and cheap pilot use different seed IDs but same terminal semantic pool. Second is a response to the first exploratory result, not a preregistered confirmation. No further terminal-directed tuning occurred. The direct computational comparison is limited to the dense-model work proxy; report CPU times separately. A stronger baseline and true end-to-end compute benchmark are required for any promoted claim.

**Terminal gate:** WP01–03 implementation and exploratory measurement complete; C1 prospectivity not demonstrated; C2 compute-matched benefit not established; C3–C7 not tested. Do not begin WP04. Preserve negative findings and source. A future authorized fresh-tranche design must address signal quality and baseline competence, with a fresh sealed evaluation. No protected integration or public certification implied by this record.
