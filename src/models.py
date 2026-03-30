import pandas as pd

from sklearn.ensemble import RandomForestClassifier, VotingClassifier, StackingClassifier, BaggingClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import GridSearchCV

import lightgbm as lgb
from xgboost import XGBClassifier


def evaluate_model(model, X_train, X_test, y_train, y_test):
    model.fit(X_train, y_train)

    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    train_acc = accuracy_score(y_train, y_train_pred)
    test_acc = accuracy_score(y_test, y_test_pred)

    return {
        "Train Acc": round(train_acc, 4),
        "Test Acc": round(test_acc, 4),
        "Precision": round(precision_score(y_test, y_test_pred, average='weighted'), 4),
        "Recall": round(recall_score(y_test, y_test_pred, average='weighted'), 4),
        "F1": round(f1_score(y_test, y_test_pred, average='weighted'), 4),
        "Fit Status": "Overfitting" if train_acc - test_acc > 0.05 else "Good Fit"
    }


def get_models():
    return {
        "RandomForest": RandomForestClassifier(),
        "LightGBM": lgb.LGBMClassifier(verbose=-1),
        "XGBoost": XGBClassifier(eval_metric='logloss')
    }


def tune_models(X_train, y_train):
    tuned = {}

    tuned["RandomForest_Tuned"] = GridSearchCV(
        RandomForestClassifier(),
        {"n_estimators": [100], "max_depth": [None, 10]},
        cv=3
    ).fit(X_train, y_train).best_estimator_

    tuned["LightGBM_Tuned"] = GridSearchCV(
        lgb.LGBMClassifier(verbose=-1),
        {"n_estimators": [100], "learning_rate": [0.1]},
        cv=3
    ).fit(X_train, y_train).best_estimator_

    tuned["XGBoost_Tuned"] = GridSearchCV(
        XGBClassifier(eval_metric='logloss'),
        {"n_estimators": [100], "max_depth": [6]},
        cv=3
    ).fit(X_train, y_train).best_estimator_

    return tuned


def get_ensembles(models):
    return {
        "Voting": VotingClassifier(
            estimators=[("rf", models["RandomForest_Tuned"]),
                        ("lgb", models["LightGBM_Tuned"]),
                        ("xgb", models["XGBoost_Tuned"])],
            voting='soft'
        ),
        "Stacking": StackingClassifier(
            estimators=[("rf", models["RandomForest_Tuned"]),
                        ("lgb", models["LightGBM_Tuned"]),
                        ("xgb", models["XGBoost_Tuned"])],
            final_estimator=LogisticRegression()
        ),
        "Bagging": BaggingClassifier(DecisionTreeClassifier(), n_estimators=50),
        "Boosting": GradientBoostingClassifier()
    }


def run_all_datasets(datasets):
    print("\nMODEL RESULTS\n")

    for name, (X_train, X_test, y_train, y_test) in datasets.items():

        results = []

        models = get_models()
        tuned = tune_models(X_train, y_train)
        ensembles = get_ensembles(tuned)

        all_models = {**models, **tuned, **ensembles}

        for m_name, model in all_models.items():
            res = evaluate_model(model, X_train, X_test, y_train, y_test)
            res["Model"] = m_name
            results.append(res)

        df = pd.DataFrame(results)
        df = df[["Model", "Train Acc", "Test Acc", "Precision", "Recall", "F1", "Fit Status"]]

        print(f"\n{name}")
        print(df.sort_values(by="Test Acc", ascending=False).to_string(index=False))