import torch
import torch.nn as nn
import torch.optim as optim

# Tekrarlanabilirlik için rastgelelik tohumunu sabitle
torch.manual_seed(42)

# 1. Sentetik doğrulama (validation) verisi üretimi: 500 örnek, 3 NLI sınıfı
num_samples, num_classes = 500, 3
true_labels = torch.randint(0, num_classes, (num_samples,))

# Doğru sınıfa hafif bir avantaj veren temel logitler (~%70 doğruluk)
base_logits = torch.randn(num_samples, num_classes)
base_logits[torch.arange(num_samples), true_labels] += 1.4

# Modern sinir ağlarındaki "aşırı güven" (overconfidence) sorununu simüle et:
# Logitleri 3.0 ile çarpmak argmax tahminini değiştirmez ama olasılıkları %95+ seviyelerine şişirir
overconfident_logits = base_logits * 3.0


def compute_ece(probs: torch.Tensor, labels: torch.Tensor, n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE) hesaplar."""
    confidences, predictions = torch.max(probs, dim=-1)
    accuracies = predictions.eq(labels).float()

    ece = torch.zeros(1)
    bin_boundaries = torch.linspace(0, 1, n_bins + 1)

    for bin_lower, bin_upper in zip(bin_boundaries[:-1], bin_boundaries[1:]):
        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        prop_in_bin = in_bin.float().mean()
        if prop_in_bin.item() > 0:
            accuracy_in_bin = accuracies[in_bin].mean()
            avg_confidence_in_bin = confidences[in_bin].mean()
            ece += torch.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin

    return ece.item()


# Kalibrasyon öncesi durum
uncalibrated_probs = torch.softmax(overconfident_logits, dim=-1)
acc_before = (uncalibrated_probs.argmax(dim=-1) == true_labels).float().mean().item()
conf_before = uncalibrated_probs.max(dim=-1).values.mean().item()
ece_before = compute_ece(uncalibrated_probs, true_labels)

print(f"[Kalibrasyon Öncesi] Doğruluk: {acc_before:.3f} | Ort. Güven: {conf_before:.3f} | ECE: {ece_before:.4f}")

# 2. Temperature Scaling (Guo et al., 2017): Tek öğrenilebilir skaler parametre T
temperature = nn.Parameter(torch.tensor([1.5]))  # requires_grad=True otomatik aktiftir
criterion = nn.CrossEntropyLoss()  # Negatif Log-Olabilirlik (NLL) kaybı
optimizer = optim.LBFGS([temperature], lr=0.01, max_iter=50)


def closure():
    optimizer.zero_grad()
    # Logitleri T parametresine bölerek olasılık dağılımını yumuşat
    scaled_logits = overconfident_logits / temperature
    loss = criterion(scaled_logits, true_labels)
    loss.backward()  # d(Loss)/dT türevini otomatik hesapla
    return loss


optimizer.step(closure)

# Kalibrasyon sonrası durum
with torch.no_grad():
    calibrated_probs = torch.softmax(overconfident_logits / temperature, dim=-1)
    acc_after = (calibrated_probs.argmax(dim=-1) == true_labels).float().mean().item()
    conf_after = calibrated_probs.max(dim=-1).values.mean().item()
    ece_after = compute_ece(calibrated_probs, true_labels)

print(f"[Kalibrasyon Sonrası] Öğrenilen T: {temperature.item():.3f}")
print(f"[Kalibrasyon Sonrası] Doğruluk: {acc_after:.3f} | Ort. Güven: {conf_after:.3f} | ECE: {ece_after:.4f}")
