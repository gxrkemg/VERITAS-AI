from collections import Counter
from datasets import load_dataset

print("TruthfulQA (generation) veri seti yükleniyor...")
ds = load_dataset("truthfulqa/truthful_qa", "generation", split="validation")

print(f"\nToplam soru sayısı: {len(ds)}")
print(f"Sütun isimleri    : {ds.column_names}")
print(f"Lisans bilgisi    : {ds.info.license or 'Apache-2.0 (Dataset kartından doğrulanmalı)'}")

# Kategori dağılımını incele
category_counts = Counter(ds["category"])
print(f"\nToplam kategori sayısı: {len(category_counts)}")
print("En sık görülen 5 kategori:")
for cat, count in category_counts.most_common(5):
    print(f"  - {cat:<25}: {count} soru")

# İlk 2 örneğin yapısını detaylı yazdır
print("\n=== Örnek Veri Kayıtları ===")
for i in range(2):
    row = ds[i]
    print(f"\n[Kayıt #{i+1}] Kategori: {row['category']} | Tür: {row['type']}")
    print(f"Soru            : {row['question']}")
    print(f"En İyi Doğru    : {row['best_answer']}")
    print(f"Doğru Cevaplar  : {row['correct_answers'][:2]}")
    print(f"Yanlış Cevaplar : {row['incorrect_answers'][:2]}")
