import numpy as np

def video_metrics(pred: np.ndarray, gt: np.ndarray):
    T = len(gt)
    accuracy = (pred == gt).sum()/T
    precisions, recalls, f1s = [], [], []
    for c in set(gt):
        tp = ((pred == c) & (gt == c)).sum()
        n_pred = (pred == c).sum()
        n_true = (gt == c).sum()
        precisions.append(tp / n_pred if n_pred > 0 else 0)
        recalls.append(tp / n_true if n_true > 0 else 0)
        f1s.append(2*recalls[-1]*precisions[-1]/(recalls[-1]+precisions[-1]) if recalls[-1] > 0 else 0)
    return {"acc": accuracy, "precision": np.mean(precisions),
            "recall": np.mean(recalls), "f1": np.mean(f1s)}


if __name__ == "__main__":
    gt = np.array([0, 0, 0, 1, 1])
    pred = np.array([0, 0, 1, 1, 1])
    for name, value in video_metrics(pred, gt).items():
        print(f"{name}: {value:.2f}")