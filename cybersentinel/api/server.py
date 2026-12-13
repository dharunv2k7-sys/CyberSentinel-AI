"""FastAPI server exposing CyberSentinel real-time flow inspection, batch analysis, and threat feed."""

from __future__ import annotations

import io
from functools import lru_cache
from typing import Any, Dict, Optional

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from cybersentinel.config import ARTIFACTS_DIR, DATA_DIR
from cybersentinel.data.loader import load_and_normalize_network_csv, summarize_traffic_dataset
from cybersentinel.pipeline import CyberSentinelPipeline


app = FastAPI(
    title="CyberSentinel AI API",
    description="Intelligent Network Intrusion Detection (ML + Cybersecurity + Deep Anomaly Detection).",
    version="1.0.0",
)


class FlowInspectRequest(BaseModel):
    flow_id: Optional[str] = Field(default="FLOW_LIVE_0001")
    timestamp: Optional[str] = Field(default="2026-02-03T12:00:00")
    src_ip: str = Field(..., examples=["203.0.113.22"])
    dst_ip: str = Field(..., examples=["10.0.1.15"])
    src_port: int = Field(default=48210, ge=0, le=65535)
    dst_port: int = Field(default=80, ge=0, le=65535)
    protocol: str = Field(default="TCP")
    service: str = Field(default="http")
    tcp_flags: str = Field(default="SYN")
    duration_sec: float = Field(default=0.15, ge=0.01)
    packets_in: int = Field(default=2, ge=0)
    packets_out: int = Field(default=480, ge=0)
    bytes_in: int = Field(default=120, ge=0)
    bytes_out: int = Field(default=28800, ge=0)
    syn_ratio: float = Field(default=0.94, ge=0.0, le=1.0)
    rst_ratio: float = Field(default=0.02, ge=0.0, le=1.0)
    failed_logins: int = Field(default=0, ge=0)
    unique_dst_ports_1m: int = Field(default=1, ge=1)
    unique_dst_hosts_1m: int = Field(default=1, ge=1)


@lru_cache(maxsize=1)
def get_pipeline() -> CyberSentinelPipeline:
    if not (ARTIFACTS_DIR / "cybersentinel_pipeline.joblib").exists():
        return CyberSentinelPipeline.train_and_evaluate(save_artifacts=True)
    return CyberSentinelPipeline.load(ARTIFACTS_DIR)


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok", "service": "CyberSentinel AI"}


@app.get("/metrics")
def metrics() -> Dict[str, Any]:
    return get_pipeline().metrics_report


@app.post("/inspect")
def inspect_flow(flow: FlowInspectRequest) -> Dict[str, Any]:
    pipeline = get_pipeline()
    return pipeline.inspect_single_flow(flow.model_dump())


@app.post("/analyze-batch")
async def analyze_batch(file: UploadFile = File(...)) -> Dict[str, Any]:
    try:
        raw_bytes = await file.read()
        df = load_and_normalize_network_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid network CSV: {exc}") from exc

    pipeline = get_pipeline()
    scored = pipeline.score_dataframe(df)
    top_threats = (
        scored.sort_values("threat_severity_score", ascending=False)
        .head(25)[
            [
                "flow_id",
                "timestamp",
                "src_ip",
                "dst_ip",
                "dst_port",
                "protocol",
                "service",
                "threat_severity_score",
                "threat_level",
                "predicted_label",
                "predicted_attack_category",
                "suspicious_behaviours",
                "mitigation_action",
            ]
        ]
        .to_dict(orient="records")
    )
    return {
        "summary": summarize_traffic_dataset(df),
        "malicious_detected": int((scored["predicted_label"] == "MALICIOUS").sum()),
        "critical_threats": int((scored["threat_level"] == "CRITICAL").sum()),
        "top_threats": top_threats,
    }


@app.get("/threats/top")
def top_threats(limit: int = 20) -> Dict[str, Any]:
    scored_path = DATA_DIR / "scored_network_flows.csv"
    if scored_path.exists():
        scored = pd.read_csv(scored_path)
    else:
        pipeline = get_pipeline()
        raw_path = DATA_DIR / "network_flows.csv"
        if raw_path.exists():
            raw_df = pd.read_csv(raw_path)
        else:
            from cybersentinel.data.simulator import generate_network_traffic
            raw_df = generate_network_traffic(pipeline.config)
        scored = pipeline.score_dataframe(raw_df)

    top_df = scored.sort_values("threat_severity_score", ascending=False).head(limit)
    return {
        "count": int(len(top_df)),
        "threats": top_df[
            [
                "flow_id",
                "timestamp",
                "src_ip",
                "dst_ip",
                "dst_port",
                "protocol",
                "service",
                "threat_severity_score",
                "threat_level",
                "predicted_attack_category",
                "suspicious_behaviours",
                "mitigation_action",
            ]
        ].to_dict(orient="records"),
    }
