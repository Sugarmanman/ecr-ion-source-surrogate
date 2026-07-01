# Results directory

This directory contains CSV files used to support the revised manuscript tables and figures.

Key files:

- `dataset_global_clean.csv`: cleaned full synthetic dataset with computed H+ fraction.
- `train_set.csv`, `val_set.csv`, `test_set.csv`: non-overlapping 70:15:15 split with random seed 42.
- `dataset_quality_report.csv`: dataset range and split summary.
- `metrics_baseline.csv`: ridge, ElasticNet, SVR-RBF, random forest, gradient boosting, data-only NN, and physics-regularized NN comparison.
- `metrics_lambda_ablation.csv`: lambda_phys ablation results.
- `metrics_sparse_summary.csv`: sparse-data interpolation results.
- `metrics_holdout.csv`: holdout and boundary-test results.
- `bo_verification.csv`: surrogate candidate verification with the reference global model.
- `metrics_optimization_comparison.csv`: Bayesian optimization versus random search on the surrogate objective.
- `runtime_benchmark.csv`: CPU runtime comparison.
