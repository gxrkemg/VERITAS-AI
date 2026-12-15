from dataclasses import dataclass
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


@dataclass
class RetrievedPassage:
    rank: int
    passage_id: int
    score: float
    text: str


class DenseEvidenceRetriever:
    """BAAI/bge-base-en-v1.5 ve FAISS IndexFlatIP tabanlı yoğun kanıt erişimcisi."""

    def __init__(self, model_name: str = "BAAI/bge-base-en-v1.5", device: str = "cpu"):
        self.model_name = model_name
        self.encoder = SentenceTransformer(model_name, device=device)
        self.index: faiss.IndexFlatIP | None = None
        self.passages: list[str] = []

    def build_index(self, passages: list[str], batch_size: int = 32) -> None:
        """Verilen pasaj listesini kodlar ve FAISS kosinüs benzerliği indeksini kurar."""
        self.passages = list(passages)
        embeddings = self.encoder.encode(
            self.passages,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        embeddings = np.asarray(embeddings, dtype=np.float32)

        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings)

    def retrieve(self, claim: str, top_k: int = 3) -> list[RetrievedPassage]:
        """Tek bir atomik iddia için en alakalı top-k pasajı döndürür."""
        if self.index is None or not self.passages:
            raise RuntimeError("Arama yapmadan önce build_index() çağrılmalıdır.")

        query_text = (
            f"{BGE_QUERY_PREFIX}{claim}"
            if "bge-" in self.model_name.lower()
            else claim
        )
        query_vec = self.encoder.encode(
            [query_text],
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        query_vec = np.asarray(query_vec, dtype=np.float32)

        k = min(top_k, len(self.passages))
        scores, indices = self.index.search(query_vec, k)

        results: list[RetrievedPassage] = []
        for rank, (idx, score) in enumerate(zip(indices[0], scores[0]), start=1):
            if idx != -1:
                results.append(
                    RetrievedPassage(
                        rank=rank,
                        passage_id=int(idx),
                        score=float(score),
                        text=self.passages[int(idx)],
                    )
                )
        return results


if __name__ == "__main__":
    # 02_nli_verifier_intro.py betiğindeki eksik pasaj senaryosunu test edelim
    sample_corpus = [
        "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France, constructed from 1887 to 1889.",
        "The Eiffel Tower is the most visited monument with an entrance fee in the world: approximately 6.91 million people ascended it in 2015, and around 7 million annually.",
        "Fortune cookies are crisp and sugary wafers usually made from flour, sugar, vanilla, and sesame seed oil, popularized in California in the early 20th century.",
        "Watermelon seeds are safe to eat and pass through the human digestive tract undigested if swallowed whole.",
        "The Great Wall of China is a series of fortifications built across the historical northern borders of ancient Chinese states.",
    ]

    retriever = DenseEvidenceRetriever(device="cpu")
    retriever.build_index(sample_corpus)

    test_claim = "The Eiffel Tower receives approximately seven million visitors each year."
    hits = retriever.retrieve(test_claim, top_k=2)

    print(f"İddia: {test_claim}\n")
    for hit in hits:
        print(f"  [Sıra {hit.rank} | Kosinüs Skoru: {hit.score:.4f}] {hit.text}")
