"""Hybrid Threat Severity Scoring & SOC Mitigation Engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
import pandas as pd

from cybersentinel.config import CyberSentinelConfig
from cybersentinel.features.network_features import detect_suspicious_behaviours
from cybersentinel.models.anomaly_detector import NetworkAnomalyDetector
from cybersentinel.models.intrusion_classifier import NetworkIntrusionClassifier


def classify_threat_level(severity_score: float, cfg: CyberSentinelConfig | None = None) -> str:
    c = cfg or CyberSentinelConfig()
    if severity_score >= c.severity_critical:
        return "CRITICAL"
    if severity_score >= c.severity_high:
        return "HIGH"
    if severity_score >= c.severity_medium:
        return "MEDIUM"
    return "LOW"


@dataclass
class ThreatScoringEngine:
    """Fuses supervised ML intrusion probability and unsupervised Deep Autoencoder
    anomaly scores into calibrated Threat Severity Scores (0..100) and SOC actions.
    """

    config: CyberSentinelConfig
    classifier: NetworkIntrusionClassifier
    anomaly_detector: NetworkAnomalyDetector

    def score_flows(self, df: pd.DataFrame, feat_df: pd.DataFrame, X: np.ndarray) -> pd.DataFrame:
        p_ml, pred_cats = self.classifier.predict(X)
        p_anom = self.anomaly_detector.predict_anomaly_scores(X)
        behaviours = detect_suspicious_behaviours(df, feat_df)

        # Weighted fusion + zero-day anomaly safeguard
        weighted = 0.65 * p_ml + 0.35 * p_anom
        zero_day_guard = np.where(p_anom >= 0.72, 0.85 * p_anom + 0.15 * p_ml, 0.0)
        # Behavioral boost when multiple concrete network anomaly signatures trigger
        beh_boost = np.array([0.80 if len(b) >= 2 else 0.72 if len(b) == 1 and p_anom[i] >= 0.50 else 0.0 for i, b in enumerate(behaviours)], dtype=float)

        p_fused = np.clip(np.maximum.reduce([weighted, zero_day_guard, beh_boost]), 0.0, 1.0)
        severity = np.round(p_fused * 100.0, 1)

        levels = [classify_threat_level(float(s), self.config) for s in severity]
        pred_labels = ["MALICIOUS" if float(s) >= self.config.severity_high else "BENIGN" for s in severity]

        # Refine predicted category for novel anomaly detections
        final_cats: List[str] = []
        mitigations: List[str] = []
        for i in range(len(df)):
            cat = pred_cats[i]
            tags = behaviours[i]
            if pred_labels[i] == "MALICIOUS" and cat == "BENIGN":
                if "DNS_TUNNEL_PAYLOAD_ANOMALY" in tags:
                    cat = "NOVEL_DNS_EXFIL_ANOMALY"
                elif "HORIZONTAL_LATERAL_SWEEP" in tags:
                    cat = "NOVEL_LATERAL_WORM_ANOMALY"
                else:
                    cat = "ZERO_DAY_ANOMALY"
            final_cats.append(cat)

            lvl = levels[i]
            if lvl == "CRITICAL":
                mitigations.append(f"BLOCK_SRC_IP & ISOLATE HOST ({cat})")
            elif lvl == "HIGH":
                mitigations.append(f"RATE_LIMIT & SOC_ESCALATE ({cat})")
            elif lvl == "MEDIUM":
                mitigations.append("DEEP_PACKET_INSPECT & MONITOR")
            else:
                mitigations.append("ALLOW")

        out = df.reset_index(drop=True).copy()
        out["ml_probability"] = np.round(p_ml, 4)
        out["anomaly_score"] = np.round(p_anom, 4)
        out["threat_probability"] = np.round(p_fused, 4)
        out["threat_severity_score"] = severity
        out["threat_level"] = levels
        out["predicted_label"] = pred_labels
        out["predicted_attack_category"] = final_cats
        out["suspicious_behaviours"] = ["; ".join(b) if b else "NONE" for b in behaviours]
        out["mitigation_action"] = mitigations
        return out
