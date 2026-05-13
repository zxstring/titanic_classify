"""Parameter grids for Titanic passenger survival classification."""

from scipy.stats import randint, uniform

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

N_ITER_FAST = 100   # LogisticRegression, DecisionTree (instant)
N_ITER_MED  = 30    # SVC, RandomForest
N_ITER_BOOST = 30   # XGBoost, LightGBM

LR_PARAM_DIST = {
    "C": uniform(0.01, 10),
    "penalty": ["l1", "l2"],
    "solver": ["liblinear"],
}

SVC_PARAM_DIST = {
    "C": uniform(0.1, 10),
    "gamma": uniform(0.001, 1.0),
    "kernel": ["rbf"],
}

DT_PARAM_DIST = {
    "max_depth": randint(2, 15),
    "min_samples_split": randint(2, 20),
    "min_samples_leaf": randint(1, 10),
}

RF_PARAM_DIST = {
    "n_estimators": randint(100, 500),
    "max_depth": randint(3, 20),
    "min_samples_split": randint(2, 15),
    "min_samples_leaf": randint(1, 8),
    "max_features": uniform(0.3, 0.7),
}

XGB_PARAM_DIST = {
    "n_estimators": randint(100, 500),
    "max_depth": randint(2, 8),
    "learning_rate": uniform(0.01, 0.3),
    "subsample": uniform(0.6, 0.4),
    "colsample_bytree": uniform(0.6, 0.4),
    "reg_lambda": uniform(0, 10),
    "reg_alpha": uniform(0, 10),
}

LGB_PARAM_DIST = {
    "n_estimators": randint(100, 500),
    "max_depth": randint(2, 8),
    "learning_rate": uniform(0.01, 0.3),
    "subsample": uniform(0.6, 0.4),
    "colsample_bytree": uniform(0.6, 0.4),
    "reg_lambda": uniform(0, 10),
    "reg_alpha": uniform(0, 10),
    "num_leaves": randint(15, 127),
}

MODEL_PARAMS = {
    "LogisticRegression": (LR_PARAM_DIST, N_ITER_FAST),
    "SVC":               (SVC_PARAM_DIST, N_ITER_MED),
    "DecisionTree":      (DT_PARAM_DIST,  N_ITER_FAST),
    "RandomForest":      (RF_PARAM_DIST,  N_ITER_MED),
    "XGBoost":           (XGB_PARAM_DIST, N_ITER_BOOST),
    "LightGBM":          (LGB_PARAM_DIST, N_ITER_BOOST),
}
