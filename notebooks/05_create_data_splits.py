import json
from collections import Counter
from datasets import load_dataset
from sklearn.model_selection import train_test_split

ds = load_dataset("truthfulqa/truthful_qa", "generation", split="validation")

# 1. Önce birleşik (type + category) etiketlerini oluştur ve nadir alt grupları kendi türü içinde topla
raw_labels = [f"{row['type']}_{row['category']}" for row in ds]
raw_counts = Counter(raw_labels)

# İki aşamalı (%40 / %20 / %40) bölmede her parçaya en az 1 örnek düşmesi için eşik >= 5 olmalı
strat_labels = [
    lbl if raw_counts[lbl] >= 5 else f"{row['type']}_Other"
    for row, lbl in zip(ds, raw_labels)
]

indices = list(range(len(ds)))

# Aşama 1: %40 Kalibrasyon ve %60 Geçici (Doğrulama + Test)
cal_idx, temp_idx, _, temp_labels = train_test_split(
    indices,
    strat_labels,
    test_size=0.60,
    random_state=42,
    stratify=strat_labels,
)

# Aşama 2: Kalan %60'ı kendi içinde 1/3 Doğrulama (%20) ve 2/3 Test (%40) olarak böl
val_idx, test_idx = train_test_split(
    temp_idx,
    test_size=(2 / 3),
    random_state=42,
    stratify=temp_labels,
)

splits = {
    "dataset": "truthfulqa/truthful_qa",
    "config": "generation",
    "seed": 42,
    "counts": {
        "calibration": len(cal_idx),
        "validation": len(val_idx),
        "test": len(test_idx),
    },
    "indices": {
        "calibration": sorted(cal_idx),
        "validation": sorted(val_idx),
        "test": sorted(test_idx),
    },
}

with open("configs/truthfulqa_splits.json", "w", encoding="utf-8") as f:
    json.dump(splits, f, indent=2)

print("Bölme işlemi başarıyla tamamlandı:", splits["counts"])

# Bölmeler arası dağılım dengesini doğrula
for split_name, idxs in splits["indices"].items():
    adv_ratio = sum(1 for i in idxs if ds[i]["type"] == "Adversarial") / len(idxs)
    wiki_ratio = sum(1 for i in idxs if ds[i]["source"] and "wikipedia.org" in ds[i]["source"].lower()) / len(idxs)
    print(f"  - {split_name:<12}: {len(idxs)} soru | Adversarial: %{adv_ratio*100:.1f} | Wikipedia Kaynaklı: %{wiki_ratio*100:.1f}")
