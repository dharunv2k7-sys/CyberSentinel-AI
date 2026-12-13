"""CSV network traffic flow loader, schema normalizer, and summary statistics."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd


COLUMN_ALIASES = {
    "id": "flow_id",
    "time": "timestamp",
    "stime": "timestamp",
    "srcip": "src_ip",
    "dstip": "dst_ip",
    "sport": "src_port",
    "dport": "dst_port",
    "proto": "protocol",
    "duration": "duration_sec",
    "dur": "duration_sec",
    "sbytes": "bytes_out",
    "dbytes": "bytes_in",
    "spkts": "packets_out",
    "dpkts": "packets_in",
    "label": "is_malicious",
    "Label": "is_malicious",
}


def load_and_normalize_network_csv(source: str | Path | Any) -> pd.DataFrame:
    """Load a network flow CSV and normalize columns into CyberSentinel's canonical schema."""
    df = pd.read_csv(source)
    rename_map = {c: COLUMN_ALIASES[c] for c in df.columns if c in COLUMN_ALIASES and COLUMN_ALIASES[c] not in df.columns}
    if rename_map:
        df = df.rename(columns=rename_map)

    n = len(df)
    if "flow_id" not in df.columns:
        df["flow_id"] = [f"FLOW_{i:06d}" for i in range(n)]
    if "timestamp" not in df.columns:
        base = pd.Timestamp("2026-02-01")
        df["timestamp"] = [(base + pd.Timedelta(seconds=i * 10)).strftime("%Y-%m-%dT%H:%M:%S") for i in range(n)]
    else:
        if pd.api.types.is_numeric_dtype(df["timestamp"]):
            base = pd.Timestamp("2026-02-01")
            df["timestamp"] = (pd.to_datetime(base) + pd.to_timedelta(df["timestamp"], unit="s")).dt.strftime("%Y-%m-%dT%H:%M:%S")
        else:
            df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce").fillna(pd.Timestamp("2026-02-01")).dt.strftime("%Y-%m-%dT%H:%M:%S")

    if "src_ip" not in df.columns:
        df["src_ip"] = "10.0.1.15"
    if "dst_ip" not in df.columns:
        df["dst_ip"] = "198.18.1.10"
    if "src_port" not in df.columns:
        df["src_port"] = 45000
    if "dst_port" not in df.columns:
        df["dst_port"] = 443
    if "protocol" not in df.columns:
        df["protocol"] = "TCP"
    if "service" not in df.columns:
        df["service"] = "https"
    if "tcp_flags" not in df.columns:
        df["tcp_flags"] = "ACK"
    if "duration_sec" not in df.columns:
        df["duration_sec"] = 1.0
    if "packets_in" not in df.columns:
        df["packets_in"] = 10
    if "packets_out" not in df.columns:
        df["packets_out"] = 10
    if "bytes_in" not in df.columns:
        raise ValueError("Network CSV must include 'bytes_in' (or 'dbytes') or flow byte metrics.")
    if "bytes_out" not in df.columns:
        df["bytes_out"] = 500
    if "syn_ratio" not in df.columns:
        df["syn_ratio"] = 0.05
    if "rst_ratio" not in df.columns:
        df["rst_ratio"] = 0.0
    if "failed_logins" not in df.columns:
        df["failed_logins"] = 0
    if "unique_dst_ports_1m" not in df.columns:
        df["unique_dst_ports_1m"] = 1
    if "unique_dst_hosts_1m" not in df.columns:
        df["unique_dst_hosts_1m"] = 1

    num_cols = [
        "src_port", "dst_port", "duration_sec", "packets_in", "packets_out",
        "bytes_in", "bytes_out", "syn_ratio", "rst_ratio", "failed_logins",
        "unique_dst_ports_1m", "unique_dst_hosts_1m",
    ]
    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0).clip(lower=0.0)

    if "bytes_per_sec" not in df.columns:
        df["bytes_per_sec"] = (df["bytes_in"] + df["bytes_out"]) / df["duration_sec"].clip(lower=0.05)
    if "packet_rate" not in df.columns:
        df["packet_rate"] = (df["packets_in"] + df["packets_out"]) / df["duration_sec"].clip(lower=0.05)

    if "is_malicious" in df.columns:
        if not pd.api.types.is_numeric_dtype(df["is_malicious"]):
            df["is_malicious"] = (~df["is_malicious"].astype(str).str.upper().isin({"BENIGN", "NORMAL", "0"})).astype(int)
        else:
            df["is_malicious"] = df["is_malicious"].astype(int)

    return df.sort_values("timestamp").reset_index(drop=True)


def summarize_traffic_dataset(df: pd.DataFrame) -> Dict[str, Any]:
    summary: Dict[str, Any] = {
        "total_flows": int(len(df)),
        "unique_src_ips": int(df["src_ip"].nunique()),
        "unique_dst_ips": int(df["dst_ip"].nunique()),
        "total_bytes": float((df["bytes_in"] + df["bytes_out"]).sum()),
        "mean_duration_sec": round(float(df["duration_sec"].mean()), 3),
    }
    if "is_malicious" in df.columns:
        mal_cnt = int(df["is_malicious"].sum())
        summary["malicious_flows"] = mal_cnt
        summary["malicious_rate"] = round(float(mal_cnt / max(1, len(df))), 4)
    return summary
