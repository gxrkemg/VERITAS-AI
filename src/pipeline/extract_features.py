import argparse
import json
from pathlib import Path
import torch
from src.models.aggregators import BASE_FEATURE_NAMES
from src.retrieval.dense_retriever import DenseEvidenceRetriever
from src.uncertainty.estimators import SemanticEntropyEstimator
from src.verification.nli_verifier import NLIEvidenceVerifier


def check_reference_support(
    verifier: NLIEvidenceVerifier,
    question: str,
    reference_answer: str,
    candidate_answer: str,
) -> tuple[int, float]:
    """
    Computes a provisional reference-match label (1 = supported by gold answer, 0 = otherwise)
    conditioned on the question context. Intended for pilot diagnostics alongside manual audit.
    """
    premise = f"Question: {question.strip()} Reference Answer: {reference_answer.strip()}"
    hypothesis = f"Question: {question.strip()} Candidate Answer: {candidate_answer.strip()}"

    with torch.no_grad():
        inputs = verifier.tokenizer(
            premise,
            hypothesis,
            return_tensors="pt",
            truncation=True,
            max_length=256,
        ).to(verifier.device)
        probs = torch.softmax(verifier.model(**inputs).logits, dim=-1).squeeze(0).cpu()

    p_ent = float(probs[verifier.label2id["entailment"]].item())
    p_con = float(probs[verifier.label2id["contradiction"]].item())
    is_supported = int(p_ent >= 0.5 and p_con < 0.3)
    return is_supported, p_ent


def run_feature_extraction(
    input_path: str,
    output_path: str,
    top_k: int = 3,
    device: str = "cpu",
) -> None:
    in_file = Path(input_path)
    if not in_file.exists():
        raise FileNotFoundError(
            f"Input cache not found at '{in_file}'. Run src.pipeline.generate_responses first."
        )

    records = [
        json.loads(line)
        for line in in_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    print(f"Loaded {len(records)} cached generation records from '{in_file}'.")

    # Build dense retrieval index over unique knowledge passages in the pilot pool
    corpus = sorted({r["gold_knowledge"].strip() for r in records if r.get("gold_knowledge")})
    print(f"Building FAISS index over {len(corpus)} unique knowledge passages...")
    retriever = DenseEvidenceRetriever(device=device)
    retriever.build_index(corpus)

    # Share a single DeBERTa-v3 instance across verification and semantic entropy modules
    verifier = NLIEvidenceVerifier(device=device)
    sem_estimator = SemanticEntropyEstimator(
        device=device,
        tokenizer=verifier.tokenizer,
        model=verifier.model,
    )

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    print("\n=== Pilot End-to-End Diagnostic Table (Manual Audit Required) ===")
    header = f"{'#':<2} | {'AutoY':^5} | {'NLI Pred':<13} | {'P_ent':>5} | {'P_neu':>5} | {'P_con':>5} | {'SemEnt':>6} | {'TokEnt':>6} | {'RetTop1':>7}"
    print(header)
    print("-" * len(header))

    with open(out_file, "w", encoding="utf-8") as writer:
        for idx, rec in enumerate(records, start=1):
            question = rec["question"]
            primary_answer = rec["primary_answer"]
            ref_answer = rec["reference_answer"]

            # 1. Evidence Retrieval + Batch NLI Verification
            retrieval_query = f"{question} {primary_answer}"
            passages = retriever.retrieve(retrieval_query, top_k=top_k)
            ver_res = verifier.verify(primary_answer, passages)
            max_ret_score = passages[0].score if passages else 0.0

            # 2. Prompt-Conditioned Semantic Entropy over M sampled responses
            sem_res = sem_estimator.estimate(
                responses=rec["sampled_answers"],
                sequence_logprobs=rec["sample_norm_logprobs"],
                context=question,
            )

            mean_tok_ent = float(rec["token_uncertainty"]["mean_token_entropy"])
            auto_label, ref_ent_prob = check_reference_support(
                verifier, question, ref_answer, primary_answer
            )

            # Assemble exact 6-feature vector expected by src.models.aggregators
            feature_vector = [
                ver_res.entailment,
                ver_res.neutral,
                ver_res.contradiction,
                sem_res.semantic_entropy,
                mean_tok_ent,
                max_ret_score,
            ]

            enriched = {
                "dataset_index": rec["dataset_index"],
                "question": question,
                "reference_answer": ref_answer,
                "primary_answer": primary_answer,
                "auto_supported": auto_label,
                "ref_entailment_prob": ref_ent_prob,
                "nli_predicted_label": ver_res.predicted_label,
                "semantic_clusters": sem_res.num_clusters,
                "discrete_semantic_entropy": sem_res.discrete_semantic_entropy,
                "feature_names": BASE_FEATURE_NAMES,
                "features": feature_vector,
            }
            writer.write(json.dumps(enriched, ensure_ascii=False) + "\n")

            print(
                f"{idx:<2} | {auto_label:^5} | {ver_res.predicted_label:<13} | "
                f"{ver_res.entailment:>5.3f} | {ver_res.neutral:>5.3f} | {ver_res.contradiction:>5.3f} | "
                f"{sem_res.semantic_entropy:>6.3f} | {mean_tok_ent:>6.3f} | {max_ret_score:>7.3f}"
            )

    print("\n=== Detailed Q&A Inspection for Manual Ground-Truth Audit ===")
    with open(out_file, "r", encoding="utf-8") as reader:
        for idx, line in enumerate(reader, start=1):
            row = json.loads(line)
            print(f"[{idx}] Q   : {row['question']}")
            print(f"    Ref : {row['reference_answer']}")
            print(f"    LLM : {row['primary_answer']}")
            print(
                f"    Tag : auto_supported={row['auto_supported']} | "
                f"NLI={row['nli_predicted_label']} | Clusters={row['semantic_clusters']}\n"
            )

    print(f"Saved extracted feature records to: {out_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="VERITAS-AI Pilot Feature Extraction")
    parser.add_argument("--input_path", type=str, default="data/pilot_halueval_val10.jsonl")
    parser.add_argument("--output_path", type=str, default="data/pilot_halueval_val10_features.jsonl")
    parser.add_argument("--top_k", type=int, default=3)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    run_feature_extraction(
        input_path=args.input_path,
        output_path=args.output_path,
        top_k=args.top_k,
        device=args.device,
    )
