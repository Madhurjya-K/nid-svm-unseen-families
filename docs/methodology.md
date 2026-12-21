# Methodology

Use only the official KDDTrain+ and KDDTest+ files. The feature schema has 41 input columns (38 numeric, three categorical); label and difficulty are excluded. Families map 39 attack types into DoS, Probe, R2L and U2R, with Normal separate. Unknown evaluation categories produce all-zero one-hot blocks.

The model is fitted on binary-stratified subsets. Each training subset gets a new ColumnTransformer; evaluation data are transformed without fitting. E1 contrasts a 6,000-record disjoint source hold-out with all 22,544 official test records after 8,000-record training. E2 separates family and novelty errors. E3 transfers source-normal thresholds. E4 trains without a family and compares a disjoint seen control. E5 uses all 125,973 training records for 300-component Nyström RBF, gamma=.01, followed by primal LinearSVC C=1.

E6 sweeps 4 C values and 3 gamma multipliers under LOFO. E7 compares ID F1 and equal-family balanced accuracy with both official and nested tests. E8 evaluates seven calibration sizes, two budgets, 50 draws, two model settings and three model seeds. E9 uses ten fresh seeds and nine paired detectors. See [protocol decisions](protocol_decisions.md) and [experimental design](experimental_design.md).
