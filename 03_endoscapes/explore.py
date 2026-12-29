#Here I reproduce Table 4: achievement rate of each CVS criterion and overall CVS
import numpy as np

from labels import load_labels, DATA_DIR

def to_array(samples):
    """List of (file_name, [c1, c2, c3]) -> array: (N, 3)."""
    return np.array([label for name, label in samples])

def compute_rates(y):
    """Share of frames where each criterion is achieved, shape (3,)."""
    return y.mean(axis=0)

def compute_overall(y):
    shared = y.all(axis=1)
    return shared.mean()


if __name__ == "__main__":
    print("split      N    C1    C2    C3  Overall")
    for split in ["train", "val", "test"]:
        samples = load_labels(f"{DATA_DIR}/{split}/annotation_ds_coco.json")
        y = to_array(samples)
        c1, c2, c3 = 100 * compute_rates(y)
        overall = 100 * compute_overall(y)
        print(f"{split:5} {len(y):6d}{c1:6.1f}{c2:6.1f}{c3:6.1f}{overall:9.1f}")