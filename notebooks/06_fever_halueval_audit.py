from collections import Counter
from datasets import load_dataset
from huggingface_hub import HfApi


def inspect_dataset_candidate(repo_id: str, config: str | None = None, split: str = "validation"):
    print(f"=== Inspecting: {repo_id} (config={config}, split={split}) ===")
    try:
        info = HfApi().dataset_info(repo_id)
        print(f"  License : {info.card_data.license if info.card_data else 'Check dataset card'}")
        ds = load_dataset(repo_id, name=config, split=split)
        print(f"  Rows    : {len(ds)}")
        print(f"  Columns : {ds.column_names}")
        print(f"  Sample 0: { {k: str(v)[:100] for k, v in ds[0].items()} }\n")
        return ds
    except Exception as exc:
        print(f"  [Skipped] Could not load directly: {type(exc).__name__}: {exc}\n")
        return None


if __name__ == "__main__":
    fever_ds = inspect_dataset_candidate("copenlu/fever_gold_evidence", split="validation")
    if fever_ds is not None and "label" in fever_ds.column_names:
        print("  FEVER Label Distribution:", dict(Counter(fever_ds["label"])), "\n")

    halu_ds = inspect_dataset_candidate("pminervini/HaluEval", config="qa", split="data")
