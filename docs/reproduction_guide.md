# Reproduction guide

Python 3.12 was validated (the measured run used 3.12.7). Other Python versions and dependency builds are not claimed bit-identical. From the repository root:

```text
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements-lock.txt
python download_data.py --dataset nsl
python -m pytest -q
python run_all_experiments.py
```

The source download helper documents options; place KDDTrain+.txt and KDDTest+.txt under data/raw. Metadata and checksums from the executed run are recorded in results/full/environment.json. No unrelated datasets are needed.

Individual experiment groups run with --experiments E1,E2,E3,E4,E5 or --experiments E6, --experiments E7, --experiments E8, or --experiments E9. E1–E5 share fitted models and execute together; E2/E3 are not separate refits. E8 requires E7 selected settings plus initial C selection; E9 requires initial C selection. The master default resolves these dependencies in order. To use a fresh evidence folder: python run_all_experiments.py --output results/repeat.

Validate all expected row counts and saved-score metrics with `python validate_outputs.py`. Independently refit all twelve E1 models with `python check_reproducibility.py`. Audit iteration-capped linear E7 settings with `python audit_linear_convergence.py`; this does not replace selection observations. Notebook dependencies are optional: `python -m pip install -r requirements-notebooks.txt`, then `jupyter lab`. The four notebooks contain executable data/measurement readers and no invented cell outputs.

Figures and tables can be regenerated without refitting using python build_outputs.py results/full. All generated model-result plots read measurements. Methodology diagrams are source-based explanatory diagrams, not experimental evidence. Their editable Mermaid and vector SVG sources are included.
