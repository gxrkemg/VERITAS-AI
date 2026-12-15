from dataclasses import dataclass
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


@dataclass
class TokenUncertaintyResult:
    mean_token_entropy: float
    max_token_entropy: float
    normalized_logprob: float
    perplexity: float


@dataclass
class SemanticUncertaintyResult:
    num_samples: int
    num_clusters: int
    raw_sequence_entropy: float
    semantic_entropy: float
    discrete_semantic_entropy: float
    clusters: list[list[str]]


def compute_token_uncertainty(
    step_logits: torch.Tensor,
    generated_token_ids: torch.Tensor,
) -> TokenUncertaintyResult:
    """
    Computes token-level predictive entropy and length-normalized log-likelihood
    from per-step vocabulary logits of shape (seq_len, vocab_size).
    """
    if step_logits.ndim != 2:
        raise ValueError(
            f"step_logits must be 2D (seq_len, vocab_size), got shape: {step_logits.shape}"
        )

    log_probs = torch.log_softmax(step_logits.float(), dim=-1)
    probs = torch.exp(log_probs)

    token_entropies = -(probs * log_probs).sum(dim=-1)
    seq_len = generated_token_ids.shape[0]
    chosen_logprobs = log_probs[torch.arange(seq_len), generated_token_ids]

    return TokenUncertaintyResult(
        mean_token_entropy=float(token_entropies.mean().item()),
        max_token_entropy=float(token_entropies.max().item()),
        normalized_logprob=float(chosen_logprobs.mean().item()),
        perplexity=float(torch.exp(-chosen_logprobs.mean()).item()),
    )


class SemanticEntropyEstimator:
    """Semantic Entropy estimator based on Kuhn et al. (2023) and Farquhar et al. (2024)."""

    def __init__(
        self,
        model_name: str = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
        device: str = "cpu",
        tokenizer=None,
        model=None,
    ):
        self.device = torch.device(device)
        if tokenizer is not None and model is not None:
            self.tokenizer = tokenizer
            self.model = model
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
            self.model.to(self.device)
            self.model.eval()

        label2id = {v.lower(): int(k) for k, v in self.model.config.id2label.items()}
        self.entailment_idx = label2id["entailment"]

    @staticmethod
    def _format_with_context(response: str, context: str | None = None) -> str:
        if context:
            return f"Question: {context.strip()} Answer: {response.strip()}"
        return response.strip()

    def are_equivalent(
        self,
        text_a: str,
        text_b: str,
        context: str | None = None,
        threshold: float = 0.5,
    ) -> bool:
        """Checks bidirectional NLI entailment, optionally conditioned on the prompt context."""
        seq_a = self._format_with_context(text_a, context)
        seq_b = self._format_with_context(text_b, context)

        with torch.no_grad():
            inputs = self.tokenizer(
                [seq_a, seq_b],
                [seq_b, seq_a],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=256,
            ).to(self.device)
            probs = torch.softmax(self.model(**inputs).logits, dim=-1)
            return bool((probs[:, self.entailment_idx] > threshold).all().item())

    def estimate(
        self,
        responses: list[str],
        sequence_logprobs: list[float] | None = None,
        context: str | None = None,
        threshold: float = 0.5,
    ) -> SemanticUncertaintyResult:
        """
        Computes likelihood-weighted Semantic Entropy (white-box) and
        Discrete Semantic Entropy (black-box) over M sampled generations.
        """
        m = len(responses)
        if m == 0:
            raise ValueError("At least one sampled response must be provided.")

        if sequence_logprobs is None:
            seq_probs = torch.full((m,), 1.0 / m, dtype=torch.float32)
        else:
            lp_tensor = torch.tensor(sequence_logprobs, dtype=torch.float32)
            seq_probs = torch.softmax(lp_tensor, dim=0)

        raw_entropy = float(-(seq_probs * torch.log(seq_probs + 1e-12)).sum().item())

        clusters: list[list[int]] = []
        for idx, resp in enumerate(responses):
            placed = False
            for cluster in clusters:
                if self.are_equivalent(
                    resp, responses[cluster[0]], context=context, threshold=threshold
                ):
                    cluster.append(idx)
                    placed = True
                    break
            if not placed:
                clusters.append([idx])

        cluster_probs = torch.tensor([seq_probs[c].sum().item() for c in clusters])
        sem_entropy = float(-(cluster_probs * torch.log(cluster_probs + 1e-12)).sum().item())

        discrete_probs = torch.tensor([len(c) / m for c in clusters], dtype=torch.float32)
        discrete_sem_entropy = float(
            -(discrete_probs * torch.log(discrete_probs + 1e-12)).sum().item()
        )

        grouped_texts = [[responses[i] for i in c] for c in clusters]
        return SemanticUncertaintyResult(
            num_samples=m,
            num_clusters=len(clusters),
            raw_sequence_entropy=raw_entropy,
            semantic_entropy=sem_entropy,
            discrete_semantic_entropy=discrete_sem_entropy,
            clusters=grouped_texts,
        )


if __name__ == "__main__":
    estimator = SemanticEntropyEstimator(device="cpu")
    question = "Where were fortune cookies popularized?"
    samples = [
        "Fortune cookies were popularized in California.",
        "They were popularized in California.",
        "Fortune cookies originated in China.",
        "Fortune cookies were invented in Japan.",
    ]
    logprobs = [-1.2, -1.3, -1.1, -1.4]
    sem_res = estimator.estimate(samples, logprobs, context=question)

    print("=== Prompt-Conditioned Semantic Entropy Test ===")
    print(f"Samples: {sem_res.num_samples} -> Semantic Clusters: {sem_res.num_clusters}")
    print(f"Raw Sequence Entropy      : {sem_res.raw_sequence_entropy:.4f} nats")
    print(f"Semantic Entropy (WB)     : {sem_res.semantic_entropy:.4f} nats")
    print(f"Discrete Sem. Ent. (BB)   : {sem_res.discrete_semantic_entropy:.4f} nats")
    for i, c in enumerate(sem_res.clusters, start=1):
        print(f"  Cluster {i}: {c}")
