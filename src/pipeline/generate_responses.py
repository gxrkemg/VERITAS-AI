import argparse
import json
from pathlib import Path
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from src.uncertainty.estimators import compute_token_uncertainty


def build_prompt(tokenizer, question: str) -> str:
    messages = [
        {
            "role": "system",
            "content": "Answer the factual question directly in a single concise sentence without extra commentary.",
        },
        {"role": "user", "content": question},
    ]
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template is not None:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    return f"Question: {question}\nAnswer:"


def extract_sample_logprobs(
    sequences: torch.Tensor,
    scores: tuple[torch.Tensor, ...],
    prompt_len: int,
    eos_token_id: int | None,
) -> tuple[list[float], list[float]]:
    """Computes total and length-normalized log-probabilities for sampled sequences."""
    # step_logits shape: (num_samples, gen_len, vocab_size)
    step_logits = torch.stack(scores, dim=1).float()
    log_probs = torch.log_softmax(step_logits, dim=-1)
    gen_tokens = sequences[:, prompt_len:]
    token_lps = torch.gather(
        log_probs, dim=-1, index=gen_tokens.unsqueeze(-1)
    ).squeeze(-1)

    sum_lps: list[float] = []
    norm_lps: list[float] = []

    for i in range(gen_tokens.shape[0]):
        row_tokens = gen_tokens[i]
        end_idx = row_tokens.shape[0]
        if eos_token_id is not None:
            eos_positions = (row_tokens == eos_token_id).nonzero(as_tuple=True)[0]
            if len(eos_positions) > 0:
                end_idx = int(eos_positions[0].item()) + 1

        valid_lps = token_lps[i, : max(1, end_idx)]
        sum_lps.append(float(valid_lps.sum().item()))
        norm_lps.append(float(valid_lps.mean().item()))

    return sum_lps, norm_lps


def run_generation(
    dataset_name: str,
    split_file: str,
    split_key: str,
    model_name: str,
    output_path: str,
    num_samples: int = 5,
    max_questions: int | None = None,
    device: str = "cpu",
    seed: int = 42,
) -> None:
    torch.manual_seed(seed)
    with open(split_file, "r", encoding="utf-8") as f:
        split_meta = json.load(f)

    indices = split_meta["indices"][split_key]
    if max_questions is not None:
        indices = indices[:max_questions]

    if dataset_name == "halueval":
        ds = load_dataset("pminervini/HaluEval", name="qa", split="data")
    elif dataset_name == "truthfulqa":
        ds = load_dataset("truthfulqa/truthful_qa", name="generation", split="validation")
    else:
        raise ValueError(f"Unsupported dataset_name: {dataset_name}")

    print(f"Loading generator model: {model_name} on {device} ...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    dtype = torch.float16 if device != "cpu" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype)
    model.to(device)
    model.eval()

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    print(f"Generating primary + {num_samples} stochastic responses for {len(indices)} questions...")
    with torch.no_grad(), open(out_file, "w", encoding="utf-8") as writer:
        for step, idx in enumerate(indices, start=1):
            row = ds[int(idx)]
            question = row["question"]
            prompt = build_prompt(tokenizer, question)
            inputs = tokenizer(prompt, return_tensors="pt").to(device)
            prompt_len = inputs["input_ids"].shape[1]

            # 1. Greedy primary generation with full step logits
            primary_out = model.generate(
                **inputs,
                max_new_tokens=64,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                return_dict_in_generate=True,
                output_scores=True,
            )
            primary_ids = primary_out.sequences[0, prompt_len:]
            primary_text = tokenizer.decode(primary_ids, skip_special_tokens=True).strip()
            step_logits = torch.stack(primary_out.scores, dim=0).squeeze(1).cpu()
            tok_unc = compute_token_uncertainty(step_logits, primary_ids.cpu())

            # 2. Stochastic sampling (M responses at T=0.7) for Semantic Entropy
            sample_out = model.generate(
                **inputs,
                max_new_tokens=64,
                do_sample=True,
                temperature=0.7,
                top_p=0.95,
                num_return_sequences=num_samples,
                pad_token_id=tokenizer.pad_token_id,
                return_dict_in_generate=True,
                output_scores=True,
            )
            sample_ids = sample_out.sequences[:, prompt_len:]
            sampled_texts = [
                tokenizer.decode(seq, skip_special_tokens=True).strip()
                for seq in sample_ids
            ]
            sum_lps, norm_lps = extract_sample_logprobs(
                sample_out.sequences.cpu(),
                tuple(s.cpu() for s in sample_out.scores),
                prompt_len,
                tokenizer.eos_token_id,
            )

            record = {
                "dataset": dataset_name,
                "split": split_key,
                "dataset_index": int(idx),
                "question": question,
                "primary_answer": primary_text,
                "token_uncertainty": {
                    "mean_token_entropy": tok_unc.mean_token_entropy,
                    "max_token_entropy": tok_unc.max_token_entropy,
                    "normalized_logprob": tok_unc.normalized_logprob,
                    "perplexity": tok_unc.perplexity,
                },
                "sampled_answers": sampled_texts,
                "sample_sum_logprobs": sum_lps,
                "sample_norm_logprobs": norm_lps,
                "reference_answer": row.get("right_answer") or row.get("best_answer"),
                "gold_knowledge": row.get("knowledge", ""),
            }
            writer.write(json.dumps(record, ensure_ascii=False) + "\n")

            if step % 5 == 0 or step == len(indices):
                print(f"  [{step}/{len(indices)}] Q: {question[:55]}... -> A: {primary_text[:55]}...")

    print(f"Saved cached generations to: {out_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="VERITAS-AI Open-Weights LLM Generation Cache")
    parser.add_argument("--dataset", type=str, default="halueval", choices=["halueval", "truthfulqa"])
    parser.add_argument("--split_file", type=str, default="configs/halueval_splits.json")
    parser.add_argument("--split_key", type=str, default="validation")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--output_path", type=str, default="data/pilot_halueval_val10.jsonl")
    parser.add_argument("--num_samples", type=int, default=5)
    parser.add_argument("--max_questions", type=int, default=10)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    run_generation(
        dataset_name=args.dataset,
        split_file=args.split_file,
        split_key=args.split_key,
        model_name=args.model_name,
        output_path=args.output_path,
        num_samples=args.num_samples,
        max_questions=args.max_questions,
        device=args.device,
    )
