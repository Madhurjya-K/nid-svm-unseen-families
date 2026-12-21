# Mathematical formulation

For binary labels, attack is the positive class. A kernel SVC score is f(x)=sum_i alpha_i y_i K(x_i,x)+b; classify as attack iff f(x)>tau. The soft-margin hinge primal is min 1/2 ||w||² + C sum_i xi_i subject to y_i(w·phi(x_i)+b)>=1-xi_i and xi_i>=0. LinearSVC instead optimises L2-regularised squared hinge in the primal.

K_linear(x,z)=x·z. K_RBF=exp(-gamma ||x-z||²). K_poly=(gamma x·z+1)^3. K_sigmoid=tanh(gamma x·z). gamma_scale=1/(p Var(X_train_encoded)). Numeric z_j=(x_j-mu_j)/sigma_j with training-only parameters.

Accuracy=(TP+TN)/N; DR=TP/(TP+FN); FPR=FP/(FP+TN); precision=TP/(TP+FP); F1=2 precision DR/(precision+DR). AUC ranks scores. Family recall counts attacks detected within one family. Protocol gap is hold-out accuracy minus official-test accuracy.

ID selects argmax validation F1. FA selects argmax mean_F mean_seed 0.5[recall_F + 1-FPR_F]. Strict nested evaluation removes outer family before all selection.

Calibration tau_alpha=Q_(1-alpha)(normal scores), with strict exceedance. Transfer error=realised FPR-alpha. Recalibration uses a disjoint sample of m target normals. Approximate normal-sampling standard deviation is sqrt(alpha(1-alpha)/m), not a finite-sample guarantee. At prevalence pi, PPV=pi DR/[pi DR+(1-pi)FPR].
