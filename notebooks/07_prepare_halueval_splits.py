import json
import numpy as np
from datasets import load_dataset
from sklearn.model_selection import train_test_split

print("Loading HaluEval (qa) dataset...")
ds = load_dataset("pminervini/HaluEval", name="qa", split="data")

# Stratify by question token/word length quartiles to balance query complexity
word_counts = np.array([len(q.split()) for q in ds["question"]])
quartiles = np.digitize(word_counts, bins=np.quantile(word_counts, [0.25, 0.50, 0.75]))

all_indices = np.arange(len(ds))
sub_idx, _, sub_q, _ = train_test_split(
    all_indices,
    quartiles,
    train_size=1000,
    random_state=42,
    stratify=quartiles,
)

# 40% Calibration (400) / 60% Temp (600)
cal_idx, temp_idx, _, temp_q = train_test_split(
    sub_idx,
    sub_q,
    test_size=0.60,
    random_state=42,
    stratify=sub_q,
)

# Split remaining 60% into 20% Validation (200) and 40% Test (400)
val_idx, test_idx = train_test_split(
    temp_idx,
    test_size=(2 / 3),
    random_state=42,
    stratify=temp_q,
)

unique_passages = len({ds[int(i)]["knowledge"] for i in sub_idx})

splits = {
    "dataset": "pminervini/HaluEval",
    "config": "qa",
    "split": "data",
    "seed": 42,
    "unique_knowledge_passages": unique_passages,
    "counts": {
        "calibration": len(cal_idx),
        "validation": len(val_idx),
        "test": len(test_idx),
    },
    "indices": {
        "calibration": sorted(int(i) for i in cal_idx),
        "validation": sorted(int(i) for i in val_idx),
        "test": sorted(int(i) for i in test_idx),
    },
}

with open("configs/halueval_splits.json", "w", encoding="utf-8") as f:
    json.dump(splits, f, indent=2)

print("HaluEval splits saved to 'configs/halueval_splits.json':", splits["counts"])
print(f"Unique paired knowledge passages in 1,000-question benchmark: {unique_passages}")
