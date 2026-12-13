"""Deep Autoencoder + Isolation Forest for zero-day network intrusion anomaly detection."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from cybersentinel.utils.math_utils import NumpyRobustScaler, PureIsolationForest


class TrafficAutoencoderNet(nn.Module):
    """Symmetric Deep Autoencoder trained strictly on benign network flows."""

    def __init__(self, in_dim: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 24),
            nn.LayerNorm(24),
            nn.SiLU(),
            nn.Linear(24, 8),
        )
        self.decoder = nn.Sequential(
            nn.Linear(8, 24),
            nn.LayerNorm(24),
            nn.SiLU(),
            nn.Linear(24, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Linear(64, in_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


@dataclass
class NetworkAnomalyDetector:
    """Unsupervised anomaly detector trained ONLY on benign traffic to catch
    unusual patterns and previously unseen network attacks.
    """

    random_seed: int = 42
    epochs: int = 24
    batch_size: int = 256
    lr: float = 1e-3
    scaler: NumpyRobustScaler = field(default_factory=NumpyRobustScaler)
    net: TrafficAutoencoderNet | None = None
    iso_forest: PureIsolationForest | None = None
    ae_p90: float = 0.5
    ae_p99: float = 2.0
    iso_p90: float = 0.5
    iso_p99: float = 0.65
    train_losses: List[float] = field(default_factory=list)

    def fit(self, X_benign: np.ndarray) -> "NetworkAnomalyDetector":
        torch.manual_seed(self.random_seed)
        np.random.seed(self.random_seed)

        X_s = np.clip(self.scaler.fit_transform(X_benign), -8.0, 8.0).astype(np.float32)
        self.net = TrafficAutoencoderNet(X_s.shape[1])
        criterion = nn.SmoothL1Loss(beta=1.0)
        optimizer = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-4)

        loader = DataLoader(TensorDataset(torch.from_numpy(X_s)), batch_size=self.batch_size, shuffle=True)
        self.train_losses = []
        self.net.train()
        for _ in range(self.epochs):
            ep_loss = 0.0
            batches = 0
            for (bx,) in loader:
                optimizer.zero_grad()
                loss = criterion(self.net(bx), bx)
                loss.backward()
                optimizer.step()
                ep_loss += float(loss.item())
                batches += 1
            self.train_losses.append(round(ep_loss / max(1, batches), 5))

        ae_err = self._raw_ae_error(X_s)
        self.ae_p90 = float(np.percentile(ae_err, 90))
        self.ae_p99 = float(max(self.ae_p90 + 1e-3, np.percentile(ae_err, 99.0)))

        self.iso_forest = PureIsolationForest(n_estimators=120, max_samples=256, random_seed=self.random_seed).fit(X_s)
        iso_raw = self.iso_forest.anomaly_score(X_s)
        self.iso_p90 = float(np.percentile(iso_raw, 90))
        self.iso_p99 = float(max(self.iso_p90 + 1e-3, np.percentile(iso_raw, 99.0)))
        return self

    def _raw_ae_error(self, X_s: np.ndarray) -> np.ndarray:
        if self.net is None:
            raise RuntimeError("Autoencoder not fitted.")
        self.net.eval()
        with torch.no_grad():
            tx = torch.from_numpy(X_s.astype(np.float32))
            recon = self.net(tx)
            return torch.mean((recon - tx) ** 2, dim=1).numpy()

    def predict_anomaly_scores(self, X: np.ndarray) -> np.ndarray:
        if self.net is None or self.iso_forest is None:
            raise RuntimeError("NetworkAnomalyDetector must be fitted first.")
        X_s = np.clip(self.scaler.transform(X), -10.0, 10.0).astype(np.float32)

        ae_err = self._raw_ae_error(X_s)
        ae_norm = (ae_err - self.ae_p90) / max(1e-4, self.ae_p99 - self.ae_p90)
        ae_prob = 1.0 / (1.0 + np.exp(-2.3 * (ae_norm - 0.55)))

        iso_raw = self.iso_forest.anomaly_score(X_s)
        iso_norm = (iso_raw - self.iso_p90) / max(1e-4, self.iso_p99 - self.iso_p90)
        iso_prob = 1.0 / (1.0 + np.exp(-2.4 * (iso_norm - 0.50)))

        return np.clip(0.68 * ae_prob + 0.32 * iso_prob, 0.0, 1.0)
