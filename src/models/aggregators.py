import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from src.evaluation.metrics import evaluate_reliability_predictions

BASE_FEATURE_NAMES = [
    "p_entail",
    "p_neutral",
    "p_contradict",
    "semantic_entropy",
    "mean_token_entropy",
    "max_retrieval_score",
]


def build_interaction_features(x_base: np.ndarray) -> np.ndarray:
    """
    Augments base verification and uncertainty features (N, 6) with explicit
    disagreement interaction terms (N, 9):
      - p_neutral * semantic_entropy: separates retriever misses from extrinsic hallucinations
      - p_entail * semantic_entropy: captures supported claims with unstable generation
      - (1 - max_retrieval_score) * p_neutral: captures low-similarity retrieval misses
    """
    x_base = np.asarray(x_base, dtype=np.float64)
    if x_base.ndim != 2 or x_base.shape[1] != 6:
        raise ValueError(f"Expected input shape (N, 6), got {x_base.shape}")

    p_ent = x_base[:, 0:1]
    p_neu = x_base[:, 1:2]
    sem_ent = x_base[:, 3:4]
    ret_score = x_base[:, 5:6]

    inter_neu_sem = p_neu * sem_ent
    inter_ent_sem = p_ent * sem_ent
    inter_miss_neu = (1.0 - ret_score) * p_neu

    return np.hstack([x_base, inter_neu_sem, inter_ent_sem, inter_miss_neu])


class RawVerifierBaseline:
    """Uncalibrated NLI entailment probability baseline."""

    def fit(self, x_cal: np.ndarray, y_cal: np.ndarray) -> "RawVerifierBaseline":
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return np.clip(x[:, 0], 1e-6, 1.0 - 1e-6)


class PlattVerifierBaseline:
    """Post-hoc Platt-scaled NLI verifier baseline."""

    def __init__(self, seed: int = 42):
        self.clf = LogisticRegression(random_state=seed)

    def fit(self, x_cal: np.ndarray, y_cal: np.ndarray) -> "PlattVerifierBaseline":
        self.clf.fit(x_cal[:, 0:3], y_cal)
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return self.clf.predict_proba(x[:, 0:3])[:, 1]


class SemanticEntropyBaseline:
    """Standalone Semantic Entropy baseline calibrated via logistic regression."""

    def __init__(self, seed: int = 42):
        self.scaler = StandardScaler()
        self.clf = LogisticRegression(random_state=seed)

    def fit(self, x_cal: np.ndarray, y_cal: np.ndarray) -> "SemanticEntropyBaseline":
        feat = self.scaler.fit_transform(x_cal[:, 3:4])
        self.clf.fit(feat, y_cal)
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        feat = self.scaler.transform(x[:, 3:4])
        return self.clf.predict_proba(feat)[:, 1]


class NaiveAverageBaseline:
    """Uncalibrated heuristic average of NLI support and inverted uncertainty."""

    def fit(self, x_cal: np.ndarray, y_cal: np.ndarray) -> "NaiveAverageBaseline":
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        p_ent = x[:, 0]
        sem_conf = np.exp(-np.clip(x[:, 3], 0.0, 10.0))
        return np.clip(0.5 * p_ent + 0.5 * sem_conf, 1e-6, 1.0 - 1e-6)


class InteractionLogisticFusion:
    """Calibrated logistic meta-estimator with disagreement interaction terms."""

    def __init__(self, c_reg: float = 1.0, seed: int = 42):
        self.scaler = StandardScaler()
        self.clf = LogisticRegression(C=c_reg, random_state=seed)

    def fit(self, x_cal: np.ndarray, y_cal: np.ndarray) -> "InteractionLogisticFusion":
        x_aug = build_interaction_features(x_cal)
        x_scaled = self.scaler.fit_transform(x_aug)
        self.clf.fit(x_scaled, y_cal)
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        x_aug = build_interaction_features(x)
        x_scaled = self.scaler.transform(x_aug)
        return self.clf.predict_proba(x_scaled)[:, 1]


class DisagreementCalibratedMLP(nn.Module):
    """
    Two-layer neural meta-estimator trained on the calibration split with
    post-hoc temperature scaling fitted strictly on the validation split.
    """

    def __init__(self, input_dim: int = 9, hidden_dim: int = 16, seed: int = 42):
        super().__init__()
        torch.manual_seed(seed)
        self.scaler = StandardScaler()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=0.1),
            nn.Linear(hidden_dim, 1),
        )
        # Parameterize temperature via exp(log_temp) so T > 0 is strictly guaranteed
        self.log_temp = nn.Parameter(torch.zeros(1))

    @property
    def temperature(self) -> torch.Tensor:
        return torch.exp(self.log_temp)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x) / self.temperature

    def fit(
        self,
        x_cal: np.ndarray,
        y_cal: np.ndarray,
        x_val: np.ndarray,
        y_val: np.ndarray,
        epochs: int = 200,
        lr: float = 1e-2,
    ) -> "DisagreementCalibratedMLP":
        x_cal_aug = build_interaction_features(x_cal)
        x_val_aug = build_interaction_features(x_val)

        x_cal_t = torch.tensor(self.scaler.fit_transform(x_cal_aug), dtype=torch.float32)
        y_cal_t = torch.tensor(y_cal, dtype=torch.float32).unsqueeze(1)

        x_val_t = torch.tensor(self.scaler.transform(x_val_aug), dtype=torch.float32)
        y_val_t = torch.tensor(y_val, dtype=torch.float32).unsqueeze(1)

        # Stage 1: Train network weights on calibration split
        self.train()
        optimizer = optim.AdamW(self.net.parameters(), lr=lr, weight_decay=1e-2)
        criterion = nn.BCEWithLogitsLoss()

        for _ in range(epochs):
            optimizer.zero_grad()
            logits = self.net(x_cal_t)
            loss = criterion(logits, y_cal_t)
            loss.backward()
            optimizer.step()

        # Stage 2: Freeze weights and optimize post-hoc temperature T on validation split
        self.eval()
        for param in self.net.parameters():
            param.requires_grad = False

        temp_optimizer = optim.LBFGS([self.log_temp], lr=0.05, max_iter=50)

        def closure():
            temp_optimizer.zero_grad()
            scaled_logits = self.forward(x_val_t)
            loss = criterion(scaled_logits, y_val_t)
            loss.backward()
            return loss

        temp_optimizer.step(closure)
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        self.eval()
        x_aug = build_interaction_features(x)
        x_t = torch.tensor(self.scaler.transform(x_aug), dtype=torch.float32)
        with torch.no_grad():
            probs = torch.sigmoid(self.forward(x_t)).squeeze(1).numpy()
        return probs


def _generate_regime_benchmark(n_samples: int = 1200, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Generates a 4-regime diagnostic testbench modeling NLI-uncertainty disagreements."""
    rng = np.random.default_rng(seed)
    features = []
    labels = []

    for _ in range(n_samples):
        regime = rng.choice(["supported_consistent", "contradicted", "retriever_miss", "extrinsic_halluc"], p=[0.35, 0.20, 0.20, 0.25])
        if regime == "supported_consistent":
            p_ent, p_neu, p_con = rng.dirichlet([18.0, 1.5, 0.5])
            sem_ent = rng.uniform(0.0, 0.35)
            tok_ent = rng.uniform(0.3, 1.1)
            ret = rng.uniform(0.75, 0.95)
            y = rng.binomial(1, 0.92)
        elif regime == "contradicted":
            p_ent, p_neu, p_con = rng.dirichlet([0.5, 1.5, 18.0])
            sem_ent = rng.uniform(0.0, 0.45)  # Confident imitative falsehood
            tok_ent = rng.uniform(0.4, 1.2)
            ret = rng.uniform(0.70, 0.92)
            y = rng.binomial(1, 0.06)
        elif regime == "retriever_miss":
            p_ent, p_neu, p_con = rng.dirichlet([1.0, 18.0, 1.0])
            sem_ent = rng.uniform(0.0, 0.30)  # Generator is internally consistent despite NEI
            tok_ent = rng.uniform(0.4, 1.1)
            ret = rng.uniform(0.35, 0.62)
            y = rng.binomial(1, 0.80)
        else:  # extrinsic_halluc
            p_ent, p_neu, p_con = rng.dirichlet([1.0, 18.0, 1.0])
            sem_ent = rng.uniform(1.05, 1.60)  # High semantic uncertainty + NEI
            tok_ent = rng.uniform(1.3, 2.4)
            ret = rng.uniform(0.40, 0.68)
            y = rng.binomial(1, 0.12)

        features.append([p_ent, p_neu, p_con, sem_ent, tok_ent, ret])
        labels.append(y)

    return np.asarray(features, dtype=np.float64), np.asarray(labels, dtype=np.int64)


if __name__ == "__main__":
    X, y = _generate_regime_benchmark(n_samples=1200, seed=42)
    # Strict 40% Calibration / 20% Validation / 40% Test split
    x_cal, y_cal = X[:480], y[:480]
    x_val, y_val = X[480:720], y[480:720]
    x_test, y_test = X[720:], y[720:]

    models = {
        "RawVerifierBaseline": RawVerifierBaseline().fit(x_cal, y_cal),
        "PlattVerifierBaseline": PlattVerifierBaseline().fit(x_cal, y_cal),
        "SemanticEntropyBaseline": SemanticEntropyBaseline().fit(x_cal, y_cal),
        "NaiveAverageBaseline": NaiveAverageBaseline().fit(x_cal, y_cal),
        "InteractionLogisticFusion": InteractionLogisticFusion().fit(x_cal, y_cal),
        "DisagreementCalibratedMLP": DisagreementCalibratedMLP().fit(x_cal, y_cal, x_val, y_val),
    }

    print(f"Learned MLP Post-Hoc Temperature T: {models['DisagreementCalibratedMLP'].temperature.item():.4f}\n")
    header = f"{'Model':<27} | {'AUROC':>6} | {'AUPRC':>6} | {'ECE(Adp)':>8} | {'Brier':>6} | {'Acc@70':>6} | {'AUARC':>6}"
    print(header)
    print("-" * len(header))

    for name, model in models.items():
        probs = model.predict_proba(x_test)
        res = evaluate_reliability_predictions(y_test, probs)
        print(
            f"{name:<27} | {res['auroc']:>6.4f} | {res['auprc']:>6.4f} | "
            f"{res['ece_adaptive']:>8.4f} | {res['brier_score']:>6.4f} | "
            f"{res['acc@cov_70']:>6.4f} | {res['auarc']:>6.4f}"
        )
