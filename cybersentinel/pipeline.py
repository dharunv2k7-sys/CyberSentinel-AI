"""End-to-end CyberSentinel AI training, zero-day evaluation, persistence, and scoring pipeline."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd

from cybersentinel.config import ARTIFACTS_DIR, DATA_DIR, CyberSentinelConfig
from cybersentinel.data.loader import summarize_traffic_dataset
from cybersentinel.data.simulator import generate_network_traffic
from cybersentinel.features.network_features import NETWORK_FEATURE_NAMES, NetworkFeatureExtractor
from cybersentinel.models.anomaly_detector import NetworkAnomalyDetector
from cybersentinel.models.intrusion_classifier import NetworkIntrusionClassifier
from cybersentinel.models.threat_scorer import ThreatScoringEngine
from cybersentinel.utils.math_utils import binary_metrics


@dataclass
class CyberSentinelPipeline:
    """Manages feature extraction, intrusion classification, deep anomaly detection,
    threat scoring, and model persistence.
    """

    config: CyberSentinelConfig
    extractor: NetworkFeatureExtractor
    scorer: ThreatScoringEngine
    metrics_report: Dict[str, Any]

    @classmethod
    def train_and_evaluate(
        cls,
        config: CyberSentinelConfig | None = None,
        save_artifacts: bool = True,
    ) -> "CyberSentinelPipeline":
        cfg = config or CyberSentinelConfig()
        raw_df = generate_network_traffic(cfg).sort_values("timestamp").reset_index(drop=True)

        unseen_set = set(cfg.unseen_attack_types)
        is_unseen = raw_df["attack_category"].astype(str).isin(unseen_set)
        split_idx = int(len(raw_df) * (1.0 - cfg.test_size))

        train_mask = (raw_df.index < split_idx) & (~is_unseen)
        test_mask = ~train_mask

        train_df = raw_df[train_mask].reset_index(drop=True)
        test_df = raw_df[test_mask].reset_index(drop=True)

        extractor = NetworkFeatureExtractor().fit(train_df)
        train_feat = extractor.transform(train_df)
        test_feat = extractor.transform(test_df)

        X_train = train_feat[NETWORK_FEATURE_NAMES].to_numpy(dtype=np.float32)
        X_test = test_feat[NETWORK_FEATURE_NAMES].to_numpy(dtype=np.float32)
        y_train = train_df["is_malicious"].to_numpy(dtype=int)
        y_test = test_df["is_malicious"].to_numpy(dtype=int)

        classifier = NetworkIntrusionClassifier(random_seed=cfg.random_seed).fit(
            X_train,
            y_train,
            train_df["attack_category"].astype(str).tolist(),
            NETWORK_FEATURE_NAMES,
        )

        # Train anomaly detector strictly on benign flows
        benign_mask = y_train == 0
        anomaly_detector = NetworkAnomalyDetector(
            random_seed=cfg.random_seed,
            epochs=cfg.ae_epochs,
            batch_size=cfg.ae_batch_size,
            lr=cfg.ae_lr,
        ).fit(X_train[benign_mask])

        scorer = ThreatScoringEngine(
            config=cfg,
            classifier=classifier,
            anomaly_detector=anomaly_detector,
        )

        scored_test = scorer.score_flows(test_df, test_feat, X_test)

        # Evaluate models
        m_ml = binary_metrics(y_test, scored_test["ml_probability"].to_numpy(), threshold=0.50)
        m_anom = binary_metrics(y_test, scored_test["anomaly_score"].to_numpy(), threshold=0.55)
        m_hyb = binary_metrics(y_test, scored_test["threat_probability"].to_numpy(), threshold=cfg.severity_high / 100.0)

        # Zero-Day Unseen Attack Benchmark
        unseen_mask = test_df["attack_category"].astype(str).isin(unseen_set).to_numpy()
        unseen_eval: Dict[str, Any] = {"count": int(unseen_mask.sum())}
        if unseen_mask.any():
            unseen_eval["supervised_ml_recall"] = round(float((scored_test.loc[unseen_mask, "ml_probability"] >= 0.50).mean()), 4)
            unseen_eval["deep_anomaly_recall"] = round(float((scored_test.loc[unseen_mask, "anomaly_score"] >= 0.55).mean()), 4)
            unseen_eval["hybrid_high_threat_recall"] = round(float((scored_test.loc[unseen_mask, "threat_severity_score"] >= cfg.severity_high).mean()), 4)
            unseen_eval["hybrid_medium_threat_recall"] = round(float((scored_test.loc[unseen_mask, "threat_severity_score"] >= cfg.severity_medium).mean()), 4)

        by_cat: Dict[str, Any] = {}
        for cat, grp in scored_test.groupby("attack_category"):
            by_cat[str(cat)] = {
                "count": int(len(grp)),
                "avg_severity": round(float(grp["threat_severity_score"].mean()), 1),
                "avg_anomaly_score": round(float(grp["anomaly_score"].mean()), 4),
                "detected_rate": round(float((grp["predicted_label"] == "MALICIOUS").mean()), 4),
            }

        metrics_report: Dict[str, Any] = {
            "dataset_summary": summarize_traffic_dataset(raw_df),
            "split": {
                "train_flows": int(len(train_df)),
                "test_flows": int(len(test_df)),
                "test_malicious": int(y_test.sum()),
            },
            "models": {
                "supervised_ml": m_ml,
                "deep_anomaly": m_anom,
                "cybersentinel_hybrid": m_hyb,
            },
            "zero_day_benchmark": unseen_eval,
            "by_attack_category": by_cat,
            "feature_importances": classifier.feature_importances_,
            "autoencoder_loss": anomaly_detector.train_losses,
        }

        pipeline = cls(
            config=cfg,
            extractor=extractor,
            scorer=scorer,
            metrics_report=metrics_report,
        )

        if save_artifacts:
            pipeline.save(ARTIFACTS_DIR)
            DATA_DIR.mkdir(parents=True, exist_ok=True)
            raw_df.to_csv(DATA_DIR / "network_flows.csv", index=False)
            scored_full = pipeline.score_dataframe(raw_df)
            scored_full.to_csv(DATA_DIR / "scored_network_flows.csv", index=False)

        return pipeline

    def score_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        work = df.sort_values("timestamp").reset_index(drop=True)
        feat_df = self.extractor.transform(work)
        X = feat_df[NETWORK_FEATURE_NAMES].to_numpy(dtype=np.float32)
        return self.scorer.score_flows(work, feat_df, X)

    def inspect_single_flow(self, flow: Dict[str, Any]) -> Dict[str, Any]:
        dur = float(max(0.05, flow.get("duration_sec", 1.0)))
        p_in = float(flow.get("packets_in", 10))
        p_out = float(flow.get("packets_out", 10))
        b_in = float(flow.get("bytes_in", 1000))
        b_out = float(flow.get("bytes_out", 1000))

        row = {
            "flow_id": flow.get("flow_id", "FLOW_LIVE_0001"),
            "timestamp": flow.get("timestamp", "2026-02-03T12:00:00"),
            "src_ip": str(flow.get("src_ip", "203.0.113.15")),
            "dst_ip": str(flow.get("dst_ip", "10.0.1.20")),
            "src_port": int(flow.get("src_port", 45000)),
            "dst_port": int(flow.get("dst_port", 443)),
            "protocol": str(flow.get("protocol", "TCP")),
            "service": str(flow.get("service", "https")),
            "tcp_flags": str(flow.get("tcp_flags", "ACK")),
            "duration_sec": dur,
            "packets_in": p_in,
            "packets_out": p_out,
            "bytes_in": b_in,
            "bytes_out": b_out,
            "syn_ratio": float(flow.get("syn_ratio", 0.05)),
            "rst_ratio": float(flow.get("rst_ratio", 0.0)),
            "failed_logins": int(flow.get("failed_logins", 0)),
            "unique_dst_ports_1m": int(flow.get("unique_dst_ports_1m", 1)),
            "unique_dst_hosts_1m": int(flow.get("unique_dst_hosts_1m", 1)),
            "bytes_per_sec": float(flow.get("bytes_per_sec", (b_in + b_out) / dur)),
            "packet_rate": float(flow.get("packet_rate", (p_in + p_out) / dur)),
        }
        scored = self.score_dataframe(pd.DataFrame([row]))
        return scored.iloc[0].to_dict()

    def save(self, directory: Path | str = ARTIFACTS_DIR) -> None:
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "config": self.config,
                "extractor": self.extractor,
                "scorer": self.scorer,
                "metrics_report": self.metrics_report,
            },
            out_dir / "cybersentinel_pipeline.joblib",
        )
        with open(out_dir / "metrics_report.json", "w", encoding="utf-8") as f:
            json.dump(self.metrics_report, f, indent=2)

    @classmethod
    def load(cls, directory: Path | str = ARTIFACTS_DIR) -> "CyberSentinelPipeline":
        bundle = joblib.load(Path(directory) / "cybersentinel_pipeline.joblib")
        return cls(
            config=bundle["config"],
            extractor=bundle["extractor"],
            scorer=bundle["scorer"],
            metrics_report=bundle["metrics_report"],
        )
