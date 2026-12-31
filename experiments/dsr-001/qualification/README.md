# DSR qualification and correction

Read [the protocol](PROTOCOL.md) and [the decision](DECISION.md) before using the original pilot. The historical archive stays intact, including its original disposition. This directory supersedes its interpretation.

## Replay

Use Python 3.10+ with NumPy. Run from this directory within GSD.

    python3 -m unittest -v
    python3 audit.py
    python3 qualify.py
    python3 challenge.py
    python3 decide.py

Tests regenerate the archived overlap measurements, replay the development controls, check all input partitions and verify a known rule. The decision script verifies source identity and denominators and reads the saved neural result. Repeating neural training requires a suitable CUDA PyTorch environment and available local GPU capacity.

    python3 -u sequence.py

The final JSON line is the endpoint. Intermediate numbers are minibatch losses. No weights are needed for the control replay. The training receipt alone cannot reconstruct weights. GPU runs can vary with floating point and library versions. A future comparative run needs checkpoint retention, counted optimizer updates including any AMP skips, and an independent replay.

## What the challenge measures

The additional symbolic comparator was specified after locking the neural run. It never receives target programs, target tables as candidate inputs, or hidden query labels. It receives all 81 complete training tables, an advantage over sampled neural training. It composes ordered pairs, deduplicates exact mappings, filters by the visible examples and predicts the most frequent surviving output for each query. Ties go to the smallest encoded output. This is a diagnostic of benchmark structure, not a matched-compute competitor.

Every program of length at most four can be cut into two pieces of length at most two, allowing an identity piece (swap twice). Both functions occur in the training bank. The complete test class is therefore covered by composing two training functions. A new truth table need not require a new operation. Future studies should separately measure interpolation within this closure and transfer outside it.
