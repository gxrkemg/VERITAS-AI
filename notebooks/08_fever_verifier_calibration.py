import ast
import numpy as np
import torch
from datasets import load_dataset
from sklearn.linear_model import LogisticRegression
from src.evaluation.metrics import evaluate_reliability_predictions
from src.verification.nli_verifier import NLIEvidenceVerifier


def parse_fever_evidence(raw_evidence) -> str:
    """Extracts concatenated evidence sentences from FEVER evidence annotations."""
    if not raw_evidence:
        return ""
    parsed = ast.literal_eval(raw_evidence) if isinstance(raw_evidence, str) else raw_evidence
    sentences = []
    for item in parsed:
        if isinstance(item, (list, tuple)) and len(item) >= 3 and item[2]:
            sentences.append(str(item[2]).strip())
    # Preserve order while deduplicating
    unique_sents = list(dict.fromkeys(sentences))
    return " ".join(unique_sents)


def main():
    print("Loading cached FEVER validation split...")
    ds = load_dataset("copenlu/fever_gold_evidence", split="validation")

    rng = np.random.default_rng(42)
    by_label: dict[str, list[tuple[str, str]]] = {
        "SUPPORTS": [],
        "REFUTES": [],
        "NOT ENOUGH INFO": [],
    }
    evidence_pool: list[str] = []

    for row in ds:
        lbl = row["label"]
        ev_text = parse_fever_evidence(row["evidence"])
        if ev_text:
            evidence_pool.append(ev_text)
        if lbl in by_label:
            by_label[lbl].append((row["claim"], ev_text))

    # Sample 200 claims per class (600 total); pair NEI claims with random distractor passages
    sampled_rows: list[tuple[str, str, str, int]] = []
    for lbl, items in by_label.items():
        chosen_idx = rng.choice(len(items), size=200, replace=False)
        for idx in chosen_idx:
            claim, ev = items[int(idx)]
            if not ev:
                ev = evidence_pool[int(rng.integers(0, len(evidence_pool)))]
            y_binary = 1 if lbl == "SUPPORTS" else 0
            sampled_rows.append((claim, ev, lbl, y_binary))

    perm = rng.permutation(len(sampled_rows))
    sampled_rows = [sampled_rows[int(i)] for i in perm]

    print("Running batch NLI verification on 600 FEVER claims...")
    verifier = NLIEvidenceVerifier(device="cpu")
    idx_ent = verifier.label2id["entailment"]
    idx_neu = verifier.label2id["neutral"]
    idx_con = verifier.label2id["contradiction"]

    nli_probs = []
    batch_size = 16
    with torch.no_grad():
        for start in range(0, len(sampled_rows), batch_size):
            batch = sampled_rows[start : start + batch_size]
            premises = [b[1] for b in batch]
            hypotheses = [b[0] for b in batch]
            inputs = verifier.tokenizer(
                premises,
                hypotheses,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=256,
            ).to(verifier.device)
            probs = torch.softmax(verifier.model(**inputs).logits, dim=-1).cpu().numpy()
            nli_probs.append(probs)

    probs_all = np.vstack(nli_probs)
    x_nli = np.column_stack([probs_all[:, idx_ent], probs_all[:, idx_neu], probs_all[:, idx_con]])
    y_all = np.array([b[3] for b in sampled_rows], dtype=np.int64)
    labels_str = [b[2] for b in sampled_rows]

    # 50% Calibration (300) / 50% Test (300)
    x_cal, y_cal = x_nli[:300], y_all[:300]
    x_test, y_test = x_nli[300:], y_all[300:]

    raw_probs = np.clip(x_test[:, 0], 1e-6, 1.0 - 1e-6)
    platt = LogisticRegression(random_state=42).fit(x_cal, y_cal)
    cal_probs = platt.predict_proba(x_test)[:, 1]

    print("\n=== FEVER Verifier Calibration Results (n=300 Test Claims) ===")
    for name, p in [("Uncalibrated P(entail)", raw_probs), ("Platt-Calibrated NLI", cal_probs)]:
        res = evaluate_reliability_predictions(y_test, p)
        print(
            f"{name:<24} | AUROC: {res['auroc']:.4f} | AUPRC: {res['auprc']:.4f} | "
            f"ECE(Adp): {res['ece_adaptive']:.4f} | Brier: {res['brier_score']:.4f} | Acc@70: {res['acc@cov_70']:.4f}"
        )

    print("\n=== Mean Predicted NLI Distribution by True FEVER Class ===")
    for cls_name in ["SUPPORTS", "REFUTES", "NOT ENOUGH INFO"]:
        mask = [l == cls_name for l in labels_str]
        mean_vec = x_nli[mask].mean(axis=0)
        print(
            f"  {cls_name:<16} -> P(entail)={mean_vec[0]:.3f} | "
            f"P(neutral)={mean_vec[1]:.3f} | P(contradict)={mean_vec[2]:.3f}"
        )


if __name__ == "__main__":
    main()
