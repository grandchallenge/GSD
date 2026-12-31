# GCL-DSR-001 — Developmental Search and Representation, exploratory tranche 01

Date: 2026-12-31. Status: WP01–03 prototype delivered; developmental-benefit gate **NOT MET**. No promotion, scale-up, certification or reactivation of archived EXACT-SCALE. Proposed for GSD's curriculum/data-control research surface; the DSR identifiers are local to this tranche, not replacements for the GSD-001 index.

## Research contract

Discover experiences that expand competence; discover abstractions that organize experience; measure which abstractions expand future learnability; feed that into experience discovery. Test the first link in isolation. A finite typed world maps three symbols in Z/4Z under ten elementary operations and compositions. The model sees four input-output demonstrations and a query, not the hidden source. Each task's semantic identity is its entire 64-state truth table, hashed after exact execution. Training: all semantics with shortest discovered program length <=2. Development/terminal evaluation: new semantics from depth 3–4, assigned by a deterministic hash. No semantic overlap. This is an **internal, same-team held-out** evaluation, not external blind certification. Probe tasks are feedback only; adaptation is on discarded copies. A separate terminal evaluation pool is not used in selection or persistent updates.

The reference learner is deliberately small (11,628 trainable parameters: fixed one-hot 108-dimensional episode input, 96-unit ReLU hidden layer, 12 logits). This is a fixed-size feedforward instrumentation baseline, not the proposed full Transformer. The task class and representation encode substantial inductive biases. No mechanism or universal curriculum claim follows from behaviour.

## Methods
- Full intervention: eight proposals including a random reference; score seven by signed gradient alignment to dev loss; test top two plus random other. Train each branch for four SGD steps, probe adaptation at 0,1,4,16, compare against random-reference branch. Select on exact accuracy, NLL tie-break, with 20% exploration and 10% archive replay. Mutate archived programs within the training pool. Persistent learner receives chosen four-step training.
- Cheap follow-up: three random candidate/reference branches, train each four steps; rotate one dev task, score query NLL at 0 and 1 adaptation steps on discarded copies. Commit the winning **pre-probe** branch; 20% random reference. This deliberately changes selection, search, and horizon together; it is an engineering cost reduction, not an isolated causal ablation. Fresh seed IDs; same finite terminal partition, and evaluation tasks can overlap across exploratory tranches.
- Controls: fixed random sampling with matched persistent training examples, and fixed random sampling with the same counted dense-layer compute. Baseline draws a task per step, adaptive branches hold the task for four steps; therefore control differences include persistence and distribution. All models use same architecture, batch size, LR and paired initial weights. Compute ledger counts forward examples plus 3 times gradient/training examples (dense-layer MAC proxy, not exact FLOPs). Candidate screening, discarded branches, adaptation, evaluation included; terminal evaluation separately charged equally. Generation, hashing, memory, cloning, Python overhead not represented by MAC proxy; CPU process time also reported. No GPU, API or paid compute allocation.

Primary outcome is mean whole-output exact query accuracy over the four adaptation checkpoints on 12 terminal-pool tasks, 64 episodes per checkpoint/task. Chance for uniform independent output symbols = 1/64 (not a competitive baseline). Each episode has distinct demonstration/query inputs; finite-state draws may repeat across episodes. Three seeds are exploratory only. Short-horizon scores are not independently validated. Fixed seeds permit same-team replay, not external blind testing.

## Reproduction
Python 3.10+ and NumPy only; no network needed. Run from this directory:
```sh
OPENBLAS_NUM_THREADS=1 python -m unittest -v
OPENBLAS_NUM_THREADS=1 python run.py
OPENBLAS_NUM_THREADS=1 python cheap.py
python summarize.py
```
Exact floating-point values may vary slightly across BLAS/platforms; timing is not a deterministic replay target. Evidence JSON writes atomically after each completed seed. A partial pilot records completed seeds but restart is not automatic. No checkpoint weights retained: deterministic rerun is the recovery route.

## Decision
WP01: implemented finite executable worlds, semantic split and tests. WP02: compact baseline and adaptation evaluator implemented. WP03: implemented and executed two exploratory interventions; evidence **does not support a compute-matched acquisition advantage**. Do not proceed to WP04 representation learning yet. Next scientific obligation, if pursued, is a better low-overhead developmental signal and a stronger task solver with a validated learnability dynamic; pre-register a fresh, independently challenged terminal partition and matched-control protocol. The current results do not distinguish absent developmental signal from inadequate learner or task design. Do not automatically rerun/tune against the same terminal pool.

## Planned later stages (not authorized by this result)
WP04 causal single-tier representation; frozen versus adaptive gating and prefix tests. WP05 2x2 factorial with compute/exposure matching, shuffled rewards, random boundaries, replay controls; interaction D-B-C+A. WP06 directed transfer interventions; WP07 independent encodings/architectures/languages; WP08 end-to-end compute-efficiency assessment. Advance only on evidence, not numerical novelty.

Repository custody: full raw traces are stored together as `evidence/full-traces.zip`. Extract into `evidence/` before recalculating the supplied checksums or summary. The archive is not necessary for a fresh run.
