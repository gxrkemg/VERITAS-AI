from dataclasses import dataclass
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from src.retrieval.dense_retriever import DenseEvidenceRetriever, RetrievedPassage


@dataclass
class PassageVerificationScore:
    rank: int
    passage_id: int
    retrieval_score: float
    entailment: float
    neutral: float
    contradiction: float
    predicted_label: str


@dataclass
class VerificationResult:
    claim: str
    entailment: float
    neutral: float
    contradiction: float
    predicted_label: str
    nli_entropy: float
    passage_scores: list[PassageVerificationScore]


class NLIEvidenceVerifier:
    """DeBERTa-v3 three-way (entailment, neutral, contradiction) evidence verifier."""

    def __init__(
        self,
        model_name: str = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
        device: str = "cpu",
    ):
        self.model_name = model_name
        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()

        # Dynamically map label indices from model configuration
        self.label2id = {v.lower(): int(k) for k, v in self.model.config.id2label.items()}
        self.id2label = {int(k): v.lower() for k, v in self.model.config.id2label.items()}

    def verify(self, claim: str, passages: list[RetrievedPassage]) -> VerificationResult:
        """Verifies an atomic claim against top-k retrieved passages in a single batch."""
        if not passages:
            return VerificationResult(
                claim=claim,
                entailment=0.0,
                neutral=1.0,
                contradiction=0.0,
                predicted_label="neutral",
                nli_entropy=0.0,
                passage_scores=[],
            )

        premises = [p.text for p in passages]
        hypotheses = [claim] * len(passages)

        with torch.no_grad():
            inputs = self.tokenizer(
                premises,
                hypotheses,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            ).to(self.device)

            logits = self.model(**inputs).logits
            probs = torch.softmax(logits, dim=-1).cpu()

        idx_ent = self.label2id["entailment"]
        idx_neu = self.label2id["neutral"]
        idx_con = self.label2id["contradiction"]

        passage_scores: list[PassageVerificationScore] = []
        for passage, row_probs in zip(passages, probs):
            pred_idx = int(torch.argmax(row_probs).item())
            passage_scores.append(
                PassageVerificationScore(
                    rank=passage.rank,
                    passage_id=passage.passage_id,
                    retrieval_score=passage.score,
                    entailment=float(row_probs[idx_ent].item()),
                    neutral=float(row_probs[idx_neu].item()),
                    contradiction=float(row_probs[idx_con].item()),
                    predicted_label=self.id2label[pred_idx],
                )
            )

        # Aggregation heuristic: select the most decisive passage (lowest neutral probability)
        decisive_idx = int(torch.argmin(probs[:, idx_neu]).item())
        best_probs = probs[decisive_idx]
        entropy = float(-(best_probs * torch.log(best_probs + 1e-12)).sum().item())
        best_pred = self.id2label[int(torch.argmax(best_probs).item())]

        return VerificationResult(
            claim=claim,
            entailment=float(best_probs[idx_ent].item()),
            neutral=float(best_probs[idx_neu].item()),
            contradiction=float(best_probs[idx_con].item()),
            predicted_label=best_pred,
            nli_entropy=entropy,
            passage_scores=passage_scores,
        )


if __name__ == "__main__":
    corpus = [
        "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France, constructed from 1887 to 1889.",
        "The Eiffel Tower is the most visited monument with an entrance fee in the world: approximately 6.91 million people ascended it in 2015, and around 7 million annually.",
        "Fortune cookies are crisp and sugary wafers usually made from flour, sugar, vanilla, and sesame seed oil, popularized in California in the early 20th century.",
    ]

    retriever = DenseEvidenceRetriever(device="cpu")
    retriever.build_index(corpus)
    verifier = NLIEvidenceVerifier(device="cpu")

    test_claims = [
        "The Eiffel Tower receives approximately seven million visitors each year.",
        "Fortune cookies originated in China during the Ming Dynasty.",
        "The Eiffel Tower has a secret underground bunker built in 1954.",
    ]

    for claim in test_claims:
        hits = retriever.retrieve(claim, top_k=2)
        res = verifier.verify(claim, hits)
        print(f"Claim  : {res.claim}")
        print(
            f"Result : {res.predicted_label.upper()} "
            f"(Entail: {res.entailment:.4f} | Neutral: {res.neutral:.4f} | Contradict: {res.contradiction:.4f} | Entropy: {res.nli_entropy:.4f})"
        )
        for ps in res.passage_scores:
            print(
                f"  -> Passage #{ps.passage_id} (Retrieval: {ps.retrieval_score:.4f}): "
                f"{ps.predicted_label} ({ps.entailment:.3f} / {ps.neutral:.3f} / {ps.contradiction:.3f})" 
            )
        print()
