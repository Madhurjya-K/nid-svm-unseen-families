# Execution report

This report distinguishes fresh measurements from manuscript reference values. All displayed run metrics below are computed from generated output files.

- linear: hold-out accuracy 0.972500; official accuracy 0.748935; gap 22.356 points; DR 0.615678; FPR 0.074967; AUC 0.801200.
- poly: hold-out accuracy 0.992222; official accuracy 0.790513; gap 20.171 points; DR 0.659446; FPR 0.036282; AUC 0.855328.
- rbf: hold-out accuracy 0.991833; official accuracy 0.774574; gap 21.726 points; DR 0.628977; FPR 0.033021; AUC 0.891411.
- sigmoid: hold-out accuracy 0.892333; official accuracy 0.761607; gap 13.073 points; DR 0.648874; FPR 0.089417; AUC 0.835584.

## Full-data scalability reference

125,973 records, 300 Nyström components: {"family_recall": {"DoS": 0.8349865951742628, "Probe": 0.8104089219330854, "R2L": 0.08249566724436742, "U2R": 0.04477611940298507}, "fit_s": 18.97, "novel_attack_recall": 0.3994666666666667, "official": {"acc": 0.7885911994322214, "auc": 0.8563929415480247, "detection_rate": 0.6570560274292839, "f1": 0.779657882570504, "fpr": 0.03758624240551951, "precision": 0.958508582471297}}

## E1–E6 agreement and differences

C-selection validation F1 values and selected C match the manuscript at its four-decimal reporting precision. Exact kernel aggregate metrics should be compared at the manuscript rounding precision, not inferred bit-identical from printed tables. The linear implementation has small row-level differences, including the second U2R fold; these are retained rather than edited to match a target value. Fresh timing values are machine-specific. The Nyström run is newly measured, not the originally reported run.

## Strict nested E7

              held_recall  normal_fpr
kernel  rule                         
linear  FA       0.373069    0.012528
        ID       0.353996    0.012472
poly    FA       0.290473    0.010417
        ID       0.360123    0.006000
rbf     FA       0.436471    0.020667
        ID       0.132090    0.004750
sigmoid FA       0.177904    0.067944
        ID       0.294545    0.013083

These use disjoint newly specified selection/evaluation seeds because manuscript seeds are unavailable. The retuned ID baseline differs from the default E4/E9 baseline.

## E8 at m=500

                            fpr  detection_rate     novel
setting kernel  alpha                                    
Default linear  0.01   0.012536        0.363421  0.099860
                0.05   0.051600        0.497756  0.205778
        poly    0.01   0.012200        0.325857  0.110352
                0.05   0.051959        0.710794  0.519755
        rbf     0.01   0.011813        0.416760  0.084661
                0.05   0.051708        0.665515  0.433803
        sigmoid 0.01   0.011753        0.050653  0.037973
                0.05   0.051726        0.266924  0.151195
FA      linear  0.01   0.012536        0.363421  0.099860
                0.05   0.051600        0.497756  0.205778
        poly    0.01   0.011795        0.387252  0.068608
                0.05   0.051321        0.560121  0.184533
        rbf     0.01   0.012351        0.455239  0.094741
                0.05   0.052356        0.570616  0.302272
        sigmoid 0.01   0.012357        0.460082  0.121040
                0.05   0.052235        0.554558  0.299196

All calibration indices are removed before evaluation. The spread across draws is retained in the raw CSV.

## E9 ten-seed official test

                  holdout_acc                 acc           detection_rate                 fpr                 auc               novel           DR_matched_0.05           DR_matched_0.01          
                         mean       std      mean       std           mean       std      mean       std      mean       std      mean       std            mean       std            mean       std
detector                                                                                                                                                                                            
gradient_boosting    0.997050  0.000533  0.788081  0.010141       0.648944  0.018178  0.028051  0.000875  0.957850  0.004997  0.331627  0.053813        0.819286  0.020788        0.426175  0.032782
linear               0.972400  0.002767  0.748709  0.004763       0.615764  0.008164  0.075605  0.000995  0.805955  0.018354  0.380133  0.031791        0.452661  0.030992        0.352030  0.023823
logistic             0.970683  0.002757  0.751105  0.008184       0.619091  0.014299  0.074441  0.001000  0.849719  0.010961  0.382213  0.040195        0.413130  0.020376        0.352264  0.019974
mlp                  0.993117  0.000940  0.781192  0.011142       0.670662  0.019018  0.072742  0.001658  0.871091  0.024559  0.443440  0.050738        0.552349  0.050458        0.444705  0.021162
one_class            0.933583  0.004139  0.781472  0.007929       0.676233  0.015246  0.079456  0.002129  0.871845  0.004578  0.412640  0.044089        0.219808  0.087660        0.119676  0.020710
poly                 0.991433  0.000861  0.792406  0.008842       0.665347  0.015260  0.039687  0.001104  0.846982  0.025486  0.431227  0.045963        0.711541  0.016620        0.243365  0.108324
random_forest        0.996700  0.000834  0.771549  0.006194       0.619520  0.010775  0.027546  0.000854  0.962481  0.001196  0.243227  0.028177        0.777932  0.017861        0.466874  0.006088
rbf                  0.991083  0.001046  0.786679  0.010134       0.650658  0.017307  0.033570  0.001545  0.885392  0.015537  0.397947  0.048110        0.676584  0.008559        0.412444  0.057913
sigmoid              0.890050  0.003735  0.755039  0.007121       0.637030  0.012833  0.089012  0.001803  0.831575  0.003789  0.471173  0.035180        0.121959  0.018595        0.046965  0.004523

Fresh seeds 3100–3109 are a replication, not an exact recovery of the manuscript. Paired Wilcoxon statistics and per-metric eight-comparison Holm correction are in e9_statistics.csv. Statistical significance is about training-subsample variability, not cross-network validity.

## E9 held-out families

                   held_recall  normal_fpr  matched_recall  matched_fpr       auc
detector                                                                         
gradient_boosting     0.248165    0.001992        0.671582     0.049967  0.940203
linear                0.330806    0.013108        0.431760     0.050000  0.662564
logistic              0.337354    0.013733        0.455210     0.050000  0.721900
mlp                   0.338299    0.005442        0.493931     0.050000  0.730509
one_class             0.714159    0.057133        0.706846     0.050000  0.911593
poly                  0.385344    0.007667        0.562787     0.050000  0.716949
random_forest         0.244976    0.001183        0.749135     0.048875  0.957898
rbf                   0.263834    0.006425        0.708014     0.050000  0.901534
sigmoid               0.353308    0.096350        0.125179     0.050000  0.765560

## Solver convergence audit

{
  "rows": 252,
  "capped_fits": 4,
  "maximum_validation_score_difference": 0.0,
  "note": "The paper fixes max_iter=5000. Capped candidates are retained, not silently retuned; this audit identifies their scope. No replacement measurements are injected into selection."
}

The fixed manuscript iteration cap is retained. These capped candidate fits are a numerical limitation, not silently relabelled as converged solutions.

## Unit and integration tests

...................s.                                                    [100%]
20 passed, 1 skipped in 15.41s

## Completeness and metric validation

```json
{
  "state": "passed",
  "checks": "Expected complete row counts, seed coverage, E8 held-out counts, E7 outer-family scope exclusion, conservative matched FPR, raw-score metric replay",
  "evidence": {
    "sensitivity_rbf.csv": {
      "rows": 96,
      "expected": 96
    },
    "e7_candidates.csv": {
      "rows": 4788,
      "expected": 4788
    },
    "e7_selected.csv": {
      "rows": 40,
      "expected": 40
    },
    "e7_official.csv": {
      "rows": 24,
      "expected": 24
    },
    "e7_nested.csv": {
      "rows": 96,
      "expected": 96
    },
    "e8_recalibration.csv": {
      "rows": 16800,
      "expected": 16800
    },
    "e9_official.csv": {
      "rows": 90,
      "expected": 90
    },
    "e9_lofo.csv": {
      "rows": 360,
      "expected": 360
    },
    "e9_attack_types.csv": {
      "rows": 3330,
      "expected": 3330
    },
    "e9_statistics.csv": {
      "rows": 40,
      "expected": 40
    }
  }
}
```

## Independent E1 refits

All twelve full-size E1 models were independently refitted. Identical decisions: True. Maximum absolute metric difference: 0. This is not a claim that E7–E9 were each rerun twice.

## Recorded completion state

```json
{
  "E1-E5": {
    "state": "completed",
    "elapsed_s": 134.24775490001775
  },
  "E6": {
    "state": "completed",
    "elapsed_s": 128.81223700009286
  },
  "E7": {
    "state": "completed",
    "elapsed_s": 1459.8620268999366
  },
  "E8": {
    "state": "completed",
    "elapsed_s": 1125.8804576999974
  },
  "E9": {
    "state": "completed",
    "elapsed_s": 1558.270363299991
  }
}
```

## Remaining limits

- The PDF does not identify the numeric E7–E9 seeds, and its E9 seed-100 figure conflicts with its new-seed claim. Fresh deterministic seeds are declared before selection.
- No exact equivalence is claimed between HistGradientBoosting and the LightGBM paper cited by the manuscript.
- E7 completely excludes the outer attack family from selection. Its final normals exclude final-model training, but are not globally reserved from all inner tuning; nested FPR is therefore not a fully selection-independent estimate.
- Finite-sample quantiles and ties do not guarantee exactly nominal FPR; matched-rate analysis records the attained value.
- Raw datasets and bulky regenerable decision-score caches are excluded from Git. Final CSV observations, environment records, figure sources and tables are committed.
- No real network deployment, drift validation or clinical/financial task is part of this project.
- No third-party redistribution rights or software license are invented.

## Local reproduction

See [reproduction guide](../../docs/reproduction_guide.md). Start from the repository root with `python run_all_experiments.py --output results/repeat`. Full protocols are CPU-heavy and do not run in CI.
