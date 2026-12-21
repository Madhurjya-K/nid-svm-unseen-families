# Experimental design

| Experiment | Training and evaluation | Repeats |
|---|---|---|
| E1 | 8,000 source train; 6,000 hold-out; full official test | 3 seeds |
| E2 | E1 scores, family/known/novel analysis | 3 seeds |
| E3 | E1 models, 5% and 1% source-normal quantiles | 3 seeds |
| E4 | 5,000 train; up to 3,000 withheld-family and 3,000 unseen normals; seen controls | 2 seeds |
| E5 | Full 125,973 source train; 300 Nyström components, gamma .01, C 1 | 1 run |
| E6 | RBF LOFO C={.1,1,10,100}, gamma multiplier={.1,1,10} | 2 fresh seeds |
| E7 | 76 candidates; ID F1 or FA balanced accuracy; strict outer-family exclusion | 3 selection and 3 final seeds |
| E8 | m={25,50,100,200,500,1000,2000}, alpha={.05,.01}, default + FA | 50 draws × 3 seeds |
| E9 | 4 SVM + logistic + forest + histogram boosting + MLP + one-class | 10 fresh seeds |

E7 has 4 linear candidates and 24 for each nonlinear kernel. Its nonlinear gamma multipliers are {.03,.1,.3,1,3,10}. Its Test A reuses E1 training draws; Test B evaluates an outer family hidden from every inner training and tuning fold.

E9 compares each of eight detectors to RBF per metric with two-sided paired Wilcoxon tests and Holm correction across eight comparisons within that metric. Saved statistics cover official accuracy, AUC, novel recall and matched 5%/1% detection; no significance is asserted from E1–E8.
