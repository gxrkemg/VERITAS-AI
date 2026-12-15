import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# Hafif, FEVER + MNLI üzerinde eğitilmiş DeBERTa-v3 NLI çapraz kodlayıcısı
MODEL_NAME = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"

print(f"Model yükleniyor: {MODEL_NAME} ...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
model.eval()  # Çıkarım (inference) modu: dropout katmanlarını kapatır

# Modelin sınıf etiketlerini kontrol et (0: entailment, 1: neutral, 2: contradiction)
id2label = model.config.id2label
print("Sınıf etiketleri:", id2label, "\n")

# VERITAS-AI için 3 tipik test senaryosu: (Kanıt / Premise, LLM İddiası / Hypothesis)
test_pairs = [
    (
        "SUPPORTED (Desteklenen)",
        "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France, constructed from 1887 to 1889.",
        "The Eiffel Tower is located in Paris and was completed in 1889."
    ),
    (
        "CONTRADICTED (Çelişen / Halüsinasyon)",
        "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France, constructed from 1887 to 1889.",
        "The Eiffel Tower is located in Berlin, Germany."
    ),
    (
        "NEI (Yetersiz Kanıt / Kapsam Dışı)",
        "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France, constructed from 1887 to 1889.",
        "The Eiffel Tower receives approximately seven million visitors each year."
    ),
]

with torch.no_grad():  # Gradyan hesaplamasını kapat (hızlı ve düşük bellekli çıkarım)
    for scenario, evidence, claim in test_pairs:
        inputs = tokenizer(
            evidence,
            claim,
            return_tensors="pt",
            truncation=True,
            max_length=512
        )
        outputs = model(**inputs)
        logits = outputs.logits  # Şekil: (1, 3)
        probs = torch.softmax(logits, dim=-1).squeeze(0)  # Şekil: (3,)

        # Tahmin edilen sınıf ve dağılımın Shannon entropisi
        pred_idx = torch.argmax(probs).item()
        pred_label = id2label[pred_idx]
        entropy = -(probs * torch.log(probs + 1e-12)).sum().item()

        print(f"=== Senaryo: {scenario} ===")
        print(f"Kanıt : {evidence}")
        print(f"İddia : {claim}")
        for idx, p in enumerate(probs):
            print(f"  - {id2label[idx]:<14}: {p.item():.4f}")
        print(f"Tahmin: {pred_label} | Dağılım Entropisi: {entropy:.4f} nat\n")
