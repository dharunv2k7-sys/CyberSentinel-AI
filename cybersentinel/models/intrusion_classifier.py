"""Supervised Intrusion Classifier combining LightGBM GBDT and PyTorch Deep MLP."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import lightgbm as lgb
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from cybersentinel.config import ATTACK_CATEGORIES
from cybersentinel.utils.math_utils import NumpyStandardScaler


class IntrusionMLPNet(nn.Module):
    """Deep tabular neural network for benign vs malicious traffic classification."""

    def __init__(self, in_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(64, 32),
            nn.LayerNorm(32),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


@dataclass
class NetworkIntrusionClassifier:
    """Classifies normal vs malicious traffic and identifies known attack categories."""

    feature_names: List[str] = field(default_factory=list)
    random_seed: int = 42
    scaler: NumpyStandardScaler = field(default_factory=NumpyStandardScaler)
    lgb_bin: lgb.Booster | None = None
    lgb_mc: lgb.Booster | None = None
    mlp_net: IntrusionMLPNet | None = None
    feature_importances_: Dict[str, float] = field(default_factory=dict)

    def fit(
        self,
        X: np.ndarray,
        y_binary: np.ndarray,
        y_categories: List[str],
        feature_names: List[str],
    ) -> "NetworkIntrusionClassifier":
        self.feature_names = list(feature_names)
        X_s = self.scaler.fit_transform(X).astype(np.float32)

        n_pos = max(1, int(np.sum(y_binary == 1)))
        n_neg = max(1, int(np.sum(y_binary == 0)))
        scale_pos = min(12.0, float(n_neg / n_pos))

        ds_bin = lgb.Dataset(X_s, label=y_binary.astype(np.float32), feature_name=self.feature_names)
        self.lgb_bin = lgb.train(
            {
                "objective": "binary",
                "metric": "binary_logloss",
                "learning_rate": 0.05,
                "num_leaves": 31,
                "feature_fraction": 0.85,
                "bagging_fraction": 0.85,
                "bagging_freq": 1,
                "scale_pos_weight": scale_pos,
                "seed": self.random_seed,
                "verbose": -1,
            },
            ds_bin,
            num_boost_round=180,
        )

        cat_to_id = {c: i for i, c in enumerate(ATTACK_CATEGORIES)}
        y_cat_int = np.array([cat_to_id.get(c, 0) for c in y_categories], dtype=np.int32)
        ds_mc = lgb.Dataset(X_s, label=y_cat_int, feature_name=self.feature_names)
        self.lgb_mc = lgb.train(
            {
                "objective": "multiclass",
                "num_class": len(ATTACK_CATEGORIES),
                "metric": "multi_logloss",
                "learning_rate": 0.05,
                "num_leaves": 31,
                "feature_fraction": 0.85,
                "seed": self.random_seed,
                "verbose": -1,
            },
            ds_mc,
            num_boost_round=140,
        )

        torch.manual_seed(self.random_seed)
        self.mlp_net = IntrusionMLPNet(X_s.shape[1])
        pos_w = torch.tensor([min(8.0, scale_pos)], dtype=torch.float32)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_w)
        optimizer = torch.optim.AdamW(self.mlp_net.parameters(), lr=2e-3, weight_decay=1e-4)

        ds = TensorDataset(torch.from_numpy(X_s), torch.from_numpy(y_binary.astype(np.float32)))
        loader = DataLoader(ds, batch_size=256, shuffle=True)
        self.mlp_net.train()
        for _ in range(16):
            for bx, by in loader:
                optimizer.zero_grad()
                loss = criterion(self.mlp_net(bx), by)
                loss.backward()
                optimizer.step()

        raw_imp = self.lgb_bin.feature_importance(importance_type="gain").astype(float)
        tot = max(1.0, float(np.sum(raw_imp)))
        self.feature_importances_ = {
            name: round(float(val / tot), 4)
            for name, val in sorted(zip(self.feature_names, raw_imp), key=lambda kv: kv[1], reverse=True)
        }
        return self

    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, List[str]]:
        if self.lgb_bin is None or self.lgb_mc is None or self.mlp_net is None:
            raise RuntimeError("NetworkIntrusionClassifier must be fitted first.")
        X_s = self.scaler.transform(X).astype(np.float32)
        p_lgb = np.asarray(self.lgb_bin.predict(X_s), dtype=np.float64)

        self.mlp_net.eval()
        with torch.no_grad():
            p_mlp = torch.sigmoid(self.mlp_net(torch.from_numpy(X_s))).numpy().astype(np.float64)

        p_mal = np.clip(0.70 * p_lgb + 0.30 * p_mlp, 0.0, 1.0)
        mc_probs = np.asarray(self.lgb_mc.predict(X_s), dtype=np.float64)
        pred_cats: List[str] = []
        for i in range(len(X_s)):
            if p_mal[i] < 0.40:
                pred_cats.append("BENIGN")
            else:
                idx = int(np.argmax(mc_probs[i, 1:])) + 1
                pred_cats.append(ATTACK_CATEGORIES[idx])
        return p_mal, pred_cats
