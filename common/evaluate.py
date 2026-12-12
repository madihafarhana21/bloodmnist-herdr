import json, numpy as np
from pathlib import Path
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score


def report(name: str, y_true: np.ndarray, y_prob: np.ndarray, train_seconds: float, n_params:int):
    """y_true: (N,) int labels; y_prob: (N, 8) softmax probabilities on the TEST split."""

    y_pred = y_prob.argmax(1)
    result = {
        "approach": name,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "auc_ovr": float(roc_auc_score(y_true, y_prob, multi_class="ovr")),
        "train_seconds": round(train_seconds, 1),
        "n_params": int(n_params),
    }

    Path("results").mkdir(exist_ok=True)
    Path(f"results/{name}.json").write_text(json.dumps(result, indent=2))
    print(result)
    return result

    

