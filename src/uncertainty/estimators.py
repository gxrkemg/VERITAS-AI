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

    # Shannon entropy over vocabulary at each generation step: H(Y_t | y_<t, x)
    token_entropies = -(probs * log_probs).sum(dim=-1)

    # Conditional log-probabilities of the actually generated tokens
    seq_len = generated_token_ids.shape[0]
    chosen_logprobs = log_probs[torch.arange(seq_len), generated_token_ids]

    mean_entropy = float(token_entropies.mean().item())
    max_entropy = float(token_entropies.max().item())
    norm_logprob = float(chosen_logprobs.mean().item())
    perplexity = float(torch.exp(-chosen_logprobs.mean()).item())

    return TokenUncertaintyResult(
        mean_token_entropy=mean_entropy,
        max_token_entropy=max_entropy,
        normalized_logprob=norm_logprob,
        perplexity=perplexity,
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

    def are_equivalent(self, text_a: str, text_b: str, threshold: float = 0.5) -> bool:
        """Checks bidirectional NLI entailment between two candidate responses."""
        with torch.no_grad():
            inputs = self.tokenizer(
                [text_a, text_b],
                [text_b, text_a],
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
        threshold: float = 0.5,
    ) -> SemanticUncertaintyResult:
        """
        Computes both likelihood-weighted Semantic Entropy (white-box) and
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

        # Greedy bidirectional entailment clustering
        clusters: list[list[int]] = []
        for idx, resp in enumerate(responses):
            placed = False
            for cluster in clusters:
                if self.are_equivalent(resp, responses[cluster[0]], threshold=threshold):
                    cluster.append(idx)
                    placed = True
                    break
            if not placed:
                clusters.append([idx])

        # 1. Likelihood-weighted Semantic Entropy (White-box)
        cluster_probs = torch.tensor([seq_probs[c].sum().item() for c in clusters])
        sem_entropy = float(-(cluster_probs * torch.log(cluster_probs + 1e-12)).sum().item())

        # 2. Discrete Semantic Entropy (Black-box / Farquhar et al., 2024)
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
    torch.manual_seed(42)

    # 1. Token-level uncertainty test (12 generated tokens, 1000-token vocabulary)
    fake_logits = torch.randn(12, 1000)
    fake_token_ids = torch.argmax(fake_logits, dim=-1)
    tok_res = compute_token_uncertainty(fake_logits, fake_token_ids)
    print("=== Token-Level Uncertainty Test ===")
    print(
        f"Mean Token Entropy: {tok_res.mean_token_entropy:.4f} | "
        f"Norm. LogProb: {tok_res.normalized_logprob:.4f} | "
        f"Perplexity: {tok_res.perplexity:.2f}\n"
    )

    # 2. Semantic Entropy test
    estimator = SemanticEntropyEstimator(device="cpu")
    samples = [
        "Fortune cookies were popularized in California.",
        "Fortune cookies became popular in California in the early 20th century.",
        "Fortune cookies originated in China.",
        "Fortune cookies were invented in Japan.",
    ]
    logprobs = [-1.2, -1.3, -1.1, -1.4]
    sem_res = estimator.estimate(samples, logprobs)

    print("=== Semantic Entropy Test ===")
    print(f"Samples: {sem_res.num_samples} -> Semantic Clusters: {sem_res.num_clusters}")
    print(f"Raw Sequence Entropy      : {sem_res.raw_sequence_entropy:.4f} nats")
    print(f"Semantic Entropy (WB)     : {sem_res.semantic_entropy:.4f} nats")
    print(f"Discrete Sem. Ent. (BB)   : {sem_res.discrete_semantic_entropy:.4f} nats")
    for i, c in enumerate(sem_res.clusters, start=1):
        print(f"  Cluster {i}: {c}")
