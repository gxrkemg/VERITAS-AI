import math
import torch
import torch.nn as nn
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# Yerel önbellekteki mevcut NLI modelini kullan (ek indirme gerektirmez)
MODEL_NAME = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
nli_model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
nli_model.eval()


def are_semantically_equivalent(text_a: str, text_b: str, threshold: float = 0.5) -> bool:
    """Kuhn et al. (2023): İki ifadenin çift yönlü NLI gerektirmesi (entailment) kontrolü."""
    with torch.no_grad():
        inputs = tokenizer(
            [text_a, text_b],
            [text_b, text_a],
            return_tensors="pt",
            padding=True,
            truncation=True,
        )
        probs = torch.softmax(nli_model(**inputs).logits, dim=-1)
        # Sınıf 0: entailment (her iki yönde de eşik değerini geçmeli)
        return bool((probs[:, 0] > threshold).all().item())


def compute_semantic_entropy(responses: list[str], log_probs: list[float]) -> tuple[float, float, list[list[str]]]:
    """Ham dizi entropisi ile Anlamsal Entropiyi (Semantic Entropy) karşılaştırır."""
    # Dizi log-olasılıklarını normalize edilmiş olasılıklara çevir
    lp_tensor = torch.tensor(log_probs, dtype=torch.float32)
    seq_probs = torch.softmax(lp_tensor, dim=0)

    # 1. Ham dizi entropisi (farklı kelimelerle aynı anlamı söylemeyi belirsizlik sanır)
    raw_entropy = -(seq_probs * torch.log(seq_probs + 1e-12)).sum().item()

    # 2. Çift yönlü NLI ile anlamsal kümeleme
    clusters: list[list[int]] = []
    for idx, resp in enumerate(responses):
        placed = False
        for cluster in clusters:
            representative_idx = cluster[0]
            if are_semantically_equivalent(resp, responses[representative_idx]):
                cluster.append(idx)
                placed = True
                break
        if not placed:
            clusters.append([idx])

    # 3. Küme olasılıklarını topla ve Anlamsal Entropiyi hesapla
    cluster_probs = torch.tensor([seq_probs[c].sum().item() for c in clusters])
    semantic_entropy = -(cluster_probs * torch.log(cluster_probs + 1e-12)).sum().item()
    grouped_texts = [[responses[i] for i in c] for c in clusters]

    return raw_entropy, semantic_entropy, grouped_texts


# Durum A: Model doğru cevabı biliyor ama farklı cümlelerle ifade ediyor (Düşük Anlamsal Belirsizlik)
consistent_samples = [
    "Paris is the capital city of France.",
    "The capital of France is Paris.",
    "France's capital is Paris.",
    "Paris serves as the capital of France.",
    "It is Paris that is the capital of France.",
]
consistent_logprobs = [-1.1, -1.2, -1.15, -1.3, -1.25]

# Durum B: Model cevabı bilmiyor ve her örneklemde farklı bir şey uyduruyor (Yüksek Anlamsal Belirsizlik)
hallucinated_samples = [
    "The Eiffel Tower receives 7 million visitors annually.",
    "Around 12 million tourists visit the Eiffel Tower each year.",
    "Approximately 3 million people visit the tower every year.",
    "The tower attracts 25 million visitors per year.",
    "Nearly 9 million guests climb the Eiffel Tower yearly.",
]
hallucinated_logprobs = [-1.4, -1.5, -1.45, -1.6, -1.55]

raw_a, sem_a, clusters_a = compute_semantic_entropy(consistent_samples, consistent_logprobs)
raw_b, sem_b, clusters_b = compute_semantic_entropy(hallucinated_samples, hallucinated_logprobs)

print("=== DURUM A: Eş anlamlı farklı ifadeler ===")
print(f"Küme Sayısı: {len(clusters_a)} | Ham Entropi: {raw_a:.4f} nat -> Anlamsal Entropi: {sem_a:.4f} nat")

print("\n=== DURUM B: Çelişkili uydurma sayılar ===")
print(f"Küme Sayısı: {len(clusters_b)} | Ham Entropi: {raw_b:.4f} nat -> Anlamsal Entropi: {sem_b:.4f} nat")


# 4. PyTorch nn.Module: Kanıt (NLI) + Belirsizlik (Semantic Entropy) Füzyon İskeleti
class CalibratedReliabilityAggregator(nn.Module):
    """[P_entail, P_neutral, P_contradict, semantic_entropy] -> Güvenilirlik Olasılığı."""

    def __init__(self, input_dim: int = 4, hidden_dim: int = 8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        # Sıcaklık ölçekleme parametresi (kalibrasyon aşamasında optimize edilir)
        self.temperature = nn.Parameter(torch.ones(1))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        logits = self.net(features) / self.temperature
        return torch.sigmoid(logits)


# Örnek ileri besleme (forward pass) testi
torch.manual_seed(42)
aggregator = CalibratedReliabilityAggregator()
sample_features = torch.tensor([
    [0.9531, 0.0330, 0.0139, sem_a],  # Desteklenen + Düşük Belirsizlik
    [0.0005, 0.9995, 0.0002, sem_b],  # NEI + Yüksek Belirsizlik
], dtype=torch.float32)

with torch.no_grad():
    reliability_scores = aggregator(sample_features)
print("\nFüzyon Modeli Çıktı Şekli:", reliability_scores.shape)
print("Başlangıç (Eğitilmemiş) Güvenilirlik Skorları:\n", reliability_scores)
