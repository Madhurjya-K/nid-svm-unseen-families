# Do kernel SVMs generalise to unseen attack families?

A reproducible NSL-KDD study of protocol gaps, leave-one-family-out (LOFO) detection, family-aware hyperparameter selection, and target-normal threshold recalibration. This repository implements the supplied IEEE Access-format manuscript by Madhurjya Kakati; the manuscript is a research draft, not evidence of a published DOI.

## What this project asks

1. How much does random hold-out accuracy overstate official-test performance?
2. Which families and known or novel attack types account for errors?
3. Which kernels detect a family that was never in training?
4. How much of the RBF failure comes from bandwidth and threshold choices?
5. Do source-normal FPR thresholds transfer to shifted normal traffic?
6. Does tuning on withheld families help a completely unseen outer family?
7. How many target normals are needed for threshold recalibration?
8. Do the findings persist across ten fresh seeds and nine detectors?

High random-split accuracy is not equivalent to detecting unseen attacks. Family recall, false-positive rate (FPR), and ranking metrics are reported separately rather than reduced to one accuracy ranking.

## Execution evidence

The code executes full-size protocols, not synthetic substitutes. The current measured completion state is recorded in [status.json](results/full/status.json), with [environment and dataset checksums](results/full/environment.json). An experiment is complete only when its successful execution appears in that record. The [execution report](results/full/COMPLETION_REPORT.md) and [results discussion](docs/results_and_discussion.md) distinguish measured, manuscript-reported and unavailable values.

All nine experiments executed at their full declared budgets. Validation checked 4,788 E7 candidate observations, 96 nested final evaluations, 16,800 E8 recalibration observations, 90 E9 official-test runs and 360 E9 LOFO runs. Unit/integration tests: **20 passed, 1 skipped** (the inherited optional UNSW test is outside this NSL-KDD study). Independent refits of all 12 E1 models produced bit-identical score arrays. The lightweight GitHub Actions workflow also passed.

Fresh measured findings:

| Measurement | Result |
|---|---|
| E7 RBF nested mean held-family recall, ID → FA | 0.1321 → 0.4365 |
| E7 RBF nested normal FPR, ID → FA | 0.0048 → 0.0207 |
| E8 default RBF, 500 target normals, 5% target | FPR 0.0517; detection 0.6655 |
| E9 nine-detector official accuracy range | 0.7487–0.7924 |
| E9 AUC: RBF / random forest / histogram boosting | 0.8854 / 0.9625 / 0.9578 |
| E9 matched-5%-FPR detection: RBF / forest / boosting | 0.6766 / 0.7779 / 0.8193 |

These are new measurements, not copied manuscript values. Numeric seeds for E7–E9 were missing from the PDF, so the declared fresh seed lists yield an independently specified replication, not an exact recreation. In particular, the paper's nested RBF recall values (0.088 → 0.324) were not reproduced numerically. Four linear tuning fits reached the fixed 5,000-iteration cap; an independent audit identified them and reproduced their scores without changing the protocol. Global selection-independent reservation of nested normal records is not specified by the paper; the outer attack family is fully excluded, while this normal-pool limitation is explicitly documented. See [protocol decisions](docs/protocol_decisions.md).

## Data and leakage controls

Use the official KDDTrain+ (125,973 records) and KDDTest+ (22,544 records) files. There are 41 input features, three categorical and 38 numeric. Label and difficulty never enter model inputs. The 39 attack types map to DoS, Probe, R2L and U2R for analysis; the learning task is binary normal versus attack. KDDTest+ contains 17 novel attack types, covering 3,750 attack records.

Each training subset gets a newly fitted one-hot encoder and numeric standard scaler. Unseen categories encode as zero vectors. No KDDTest+ record is used to fit models, preprocessing or hyperparameters. E8's explicit exception uses a disjoint sample of target normals only to set a threshold, then removes those records from evaluation. In E7's strict nested test, the outer family is removed before **all** inner fitting and selection, including preprocessing.

## Experiments

| ID | Protocol | Full budget |
|---|---|---|
| E1 | Random hold-out versus official split | 8,000 train; 6,000 disjoint hold-out; 3 seeds |
| E2 | Family, known/novel and type-level errors | E1 official-test scores |
| E3 | Transfer 5% and 1% source-normal thresholds | Same E1 models and hold-out |
| E4 | LOFO with disjoint seen-family control | 5,000 train; cap 3,000 family + 3,000 normals; 2 seeds |
| E5 | Full-data approximate RBF reference | 300 Nyström components; gamma=.01; LinearSVC C=1 |
| E6 | RBF C–gamma sensitivity | 4 C values × 3 bandwidths × 4 families × 2 new seeds |
| E7 | ID versus family-aware selection | 76 candidates; 3 selection seeds; Test A official; Test B strict nested |
| E8 | Target-normal recalibration | 7 sizes × 2 budgets × 50 draws × 3 seeds × 8 models |
| E9 | Paired replication and baselines | 10 fresh seeds × 9 detectors; official + LOFO |

The four kernels are primal linear squared-hinge SVM, RBF, cubic polynomial (coef0=1), and sigmoid (coef0=0). Additional detectors are L2 logistic regression, a 300-tree random forest, histogram gradient boosting (not LightGBM), a 100-unit ReLU MLP, and an RBF one-class SVM fitted on normal records only. Baseline settings follow the manuscript's scikit-learn table; no baseline is tuned on KDDTest+.

Accuracy, detection rate, FPR, precision, F1 and AUC are measured. E9 tests accuracy, AUC, novel recall, and matched-FPR detection against RBF using paired two-sided Wilcoxon tests and Holm correction within each eight-comparison metric family. Matched-FPR thresholds use evaluation labels and are **analysis only**, not deployable calibration. Finite samples and score ties mean an exact nominal fraction may not be attainable; realised rates are saved.

## Run locally (Windows)

```text
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements-lock.txt
python download_data.py --dataset nsl
python -m pytest -q
python run_all_experiments.py
```

A fresh full replication can be placed in a new folder:

```text
python run_all_experiments.py --output results/repeat
python run_all_experiments.py --experiments E7 --output results/repeat
python build_outputs.py results/full
```

E1–E5 execute together because they share the same fitted models. E8 requires E7 selection and initial C-selection outputs; E9 needs initial C selection. The default master command resolves the order. E7 checkpoints completed selection folds. Lightweight tests and syntax validation run in GitHub Actions; expensive full experiments do not run on every commit. [Reproduction details](docs/reproduction_guide.md).

## Repository map

```text
config/                  Human-readable full experimental and model protocol records
configs/                 Preserved earlier paper/smoke configurations
src/preprocessing/       Data, encoding and scaling interfaces
src/models/              Four SVM and baseline model factories
src/experiments/          Executable E1–E9 entry points
src/evaluation/           Metrics, thresholds and statistical tests
src/visualization/        Figure and table interfaces
nid_svm.py               Preserved E1–E5 implementation
sensitivity.py           Preserved E6 implementation
study.py                 E7–E9 algorithms and deterministic helpers
run_all_experiments.py   Master execution, logs, environment and completion state
build_outputs.py         Actual-result plots, tables, editable methodology diagrams
finalize_results.py      Manuscript comparison and completion report
original/                Unmodified supplied source copies
supplied_results/        Historical supplied values, never new measurement inputs
results/full/            Fresh raw CSVs, configurations, logs and result tables
figures/                 PNG, PDF and SVG result visualisations
 diagrams/               Editable Mermaid and generated PNG/PDF/SVG workflow diagrams
notebooks/               EDA, preprocessing, experiment analysis and figures
 tests/                  Leakage, threshold, metric, sampler and model validation
 docs/                   Methodology, mathematics, decisions, execution and discussion
```

Raw data, virtual environments, temporary caches and bulky regenerable score archives are not committed. Downloaded files are verified by SHA-256. Source score caches remain available in the local run and can be regenerated. Public availability is not a data license; see [rights notice](LICENSE_NOTICE.md) and [dataset documentation](DATASETS.md).

## Figures and tables

[Protocol gap](figures/performance/protocol_gap.png), [LOFO with seen controls](figures/comparisons/lofo_seen_control.png), [bandwidth sensitivity](figures/sensitivity/rbf_bandwidth.png), [nested selection](figures/comparisons/family_aware_nested.png), [recalibration](figures/performance/recalibration.png), and [baseline comparison](figures/comparisons/baseline_detectors.png) are generated from saved measurements, not manuscript screenshots. Every plot has Python source and PNG/PDF/SVG exports. Methodology diagrams include Mermaid source. Tables are available in [CSV and Markdown](results/full/tables/).

## Limitations

NSL-KDD is old simulated traffic. LOFO emulates new families rather than establishing performance on genuine zero-day attacks. U2R is tiny; training subsets often contain only a handful of its records. Removing a family changes class balance. E1–E8 have few seeds; the E9 tests measure only seed variation, not the choice of benchmark. Target-normal recalibration assumes clean representative normals and does not solve drift. Machine-specific runtimes are fresh measurements. The missing extension seeds and conflicting E9 seed example prevent an exact bitwise recreation of the complete paper. No result is edited to force agreement with a reference table.
