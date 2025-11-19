from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC


def train_model_on_embedings(model_name, train_emb, train_y):
    """Train a classifier on embeddings based on model name."""
    model_configs = {
        "LogReg": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            use_label_encoder=False,
            eval_metric="logloss"
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=100,
            max_depth=5,
            class_weight="balanced",
            n_jobs=-1,
            random_state=42
        ),
        "SVC": SVC(
            kernel="rbf",
            class_weight="balanced",
            probability=True,
            random_state=42
        )
    }

    clf = model_configs[model_name]
    clf.fit(train_emb, train_y)
    print(f"Trained {model_name} on embeddings")
    return clf

def model_classification(test_emb, test_y, clf):

    preds = clf.predict(test_emb)
    probs = clf.predict_proba(test_emb)[:, 1]  # P(stress=1)

    acc  = accuracy_score(test_y, preds)
    f1   = f1_score(test_y, preds, average='weighted')
    prec = precision_score(test_y, preds, average='weighted')
    rec  = recall_score(test_y, preds, average='weighted')

    return {
        'accuracy': acc,
        'f1': f1,
        'precision': prec,
        'recall': rec
    }


def train_classification_on_embedings(train_emb, train_y, test_emb, test_y):

    model_names = ["LogReg", "XGBoost", "RandomForest", "SVC"]
    results = {}

    for name in model_names:
        clf = train_model_on_embedings(name, train_emb, train_y)
        eval_res = model_classification(test_emb, test_y, clf)
        results[name] = eval_res

    print("\n Evaluation Results:")
    for name, metrics in results.items():
        print(
            f"  [{name}] "
            f"acc {metrics['accuracy']:.3f} | "
            f"f1 {metrics['f1']:.3f} | "
            f"prec {metrics['precision']:.3f} | "
            f"rec {metrics['recall']:.3f}"
        )

    return results
