# Data

Raw files are not committed. Only official NSL-KDD KDDTrain+ and KDDTest+ are required. See ../DATASETS.md, acquisition.json and the automated download helper. The paper's expected counts are 125,973 train and 22,544 test records; 3,750 official-test attacks have types absent from training. These expectations are tested, not hardcoded into measured result files. The run records SHA-256 hashes. No test record enters model or preprocessing fitting; E8 is the explicitly documented normal-only threshold-calibration exception.
