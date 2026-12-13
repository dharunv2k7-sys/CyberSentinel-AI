"""Comprehensive pytest suite for CyberSentinel AI."""

from __future__ import annotations

import io

from fastapi.testclient import TestClient

from cybersentinel.config import CyberSentinelConfig
from cybersentinel.data.loader import load_and_normalize_network_csv
from cybersentinel.data.simulator import generate_network_traffic
from cybersentinel.features.network_features import NETWORK_FEATURE_NAMES, NetworkFeatureExtractor
from cybersentinel.pipeline import CyberSentinelPipeline


def test_network_traffic_simulator_and_features() -> None:
    cfg = CyberSentinelConfig(n_flows=2200)
    df = generate_network_traffic(cfg)
    assert len(df) == 2200
    assert set(cfg.unseen_attack_types).issubset(set(df["attack_category"].unique()))

    ext = NetworkFeatureExtractor().fit(df)
    feat = ext.transform(df)
    assert feat[NETWORK_FEATURE_NAMES].isna().sum().sum() == 0


def test_end_to_end_pipeline_and_zero_day_detection(tmp_path) -> None:
    cfg = CyberSentinelConfig(n_flows=3200, ae_epochs=8)
    pipeline = CyberSentinelPipeline.train_and_evaluate(config=cfg, save_artifacts=False)

    hyb = pipeline.metrics_report["models"]["cybersentinel_hybrid"]
    zd = pipeline.metrics_report["zero_day_benchmark"]
    assert hyb["roc_auc"] >= 0.90
    assert zd["count"] > 0
    assert zd["deep_anomaly_recall"] >= 0.70

    pipeline.save(tmp_path)
    loaded = CyberSentinelPipeline.load(tmp_path)

    benign = loaded.inspect_single_flow(
        {
            "src_ip": "10.0.1.24",
            "dst_ip": "198.18.1.12",
            "dst_port": 443,
            "protocol": "HTTPS",
            "service": "https",
            "duration_sec": 2.2,
            "packets_in": 24,
            "packets_out": 12,
            "bytes_in": 14000,
            "bytes_out": 2000,
            "syn_ratio": 0.08,
        }
    )
    attack = loaded.inspect_single_flow(
        {
            "src_ip": "10.0.3.22",
            "dst_ip": "198.18.1.12",
            "dst_port": 53,
            "protocol": "DNS",
            "service": "dns",
            "tcp_flags": "NONE",
            "duration_sec": 75.0,
            "packets_in": 80,
            "packets_out": 90,
            "bytes_in": 15000,
            "bytes_out": 42000,
            "syn_ratio": 0.0,
        }
    )
    assert 0.0 <= benign["threat_severity_score"] <= 100.0
    assert attack["threat_severity_score"] > benign["threat_severity_score"]
    assert attack["predicted_label"] == "MALICIOUS"


def test_csv_loader_and_fastapi_endpoints() -> None:
    from cybersentinel.api import server

    cfg = CyberSentinelConfig(n_flows=2200, ae_epochs=6)
    test_pipe = CyberSentinelPipeline.train_and_evaluate(config=cfg, save_artifacts=False)
    server.get_pipeline.cache_clear()
    server.get_pipeline = lambda: test_pipe  # type: ignore[assignment]

    client = TestClient(server.app)
    assert client.get("/health").status_code == 200

    r_ins = client.post(
        "/inspect",
        json={
            "src_ip": "203.0.113.19",
            "dst_ip": "10.0.1.10",
            "dst_port": 80,
            "protocol": "TCP",
            "service": "http",
            "tcp_flags": "SYN",
            "duration_sec": 0.1,
            "packets_in": 1,
            "packets_out": 600,
            "bytes_in": 60,
            "bytes_out": 36000,
            "syn_ratio": 0.96,
        },
    )
    assert r_ins.status_code == 200
    assert r_ins.json()["threat_severity_score"] >= 65.0

    csv_text = "src_ip,dst_ip,dst_port,protocol,service,bytes_in,bytes_out,syn_ratio\n203.0.113.5,10.0.1.5,80,TCP,http,60,32000,0.95\n"
    norm = load_and_normalize_network_csv(io.StringIO(csv_text))
    assert len(norm) == 1

    r_batch = client.post("/analyze-batch", files={"file": ("flows.csv", csv_text, "text/csv")})
    assert r_batch.status_code == 200
    assert r_batch.json()["summary"]["total_flows"] == 1
