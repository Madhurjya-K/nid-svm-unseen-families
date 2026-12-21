# Implementation details

Top-level nid_svm.py and sensitivity.py preserve supplied E1–E6 algorithms and draw ordering. study.py contains E7–E9 and common deterministic model, LOFO, score and threshold helpers. src/ exposes modular named entry points, delegating to those tested implementations rather than maintaining divergent copies. build_outputs.py converts real measurements to editable vector/raster figures and CSV/Markdown tables. run_all_experiments.py owns process-level logs, configuration metadata, dataset checksums and completion records.

E7 checkpoints completed inner folds. The default master command reruns E1–E6 but reuses E7 selection checkpoints; use a new --output path for a wholly independent rerun. Raw E1 scores, E7/E9 decision-score caches and E7 fold checkpoints are excluded from Git to avoid duplicate bulky outputs, but final raw CSV measurements and environment metadata are included. Dataset and supplied-result folders are never used as measured-output inputs.
