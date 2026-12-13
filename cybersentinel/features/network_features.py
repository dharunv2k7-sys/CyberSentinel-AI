"""Network flow feature engineering, per-service baseline residuals, and behavior detection."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


NETWORK_FEATURE_NAMES = [
    "log_duration",
    "log_packets_in",
    "log_packets_out",
    "log_bytes_in",
    "log_bytes_out",
    "log_bytes_per_sec",
    "log_packet_rate",
    "byte_asymmetry",
    "bytes_per_packet_out",
    "bytes_per_packet_in",
    "syn_ratio",
    "rst_ratio",
    "failed_logins",
    "unique_dst_ports_1m",
    "unique_dst_hosts_1m",
    "is_privileged_port",
    "is_rare_high_port",
    "is_external_src",
    "service_bytes_out_z",
    "service_duration_z",
    "hour_sin",
    "hour_cos",
    "protocol_idx",
    "service_idx",
]


@dataclass
class NetworkFeatureExtractor:
    """Learns benign per-service flow baselines and extracts cybersecurity flow features."""

    service_stats: Dict[str, Dict[str, Tuple[float, float]]] = field(default_factory=dict)
    global_bytes_out: Tuple[float, float] = (6.0, 1.5)
    global_duration: Tuple[float, float] = (1.0, 1.0)
    protocol_vocab: Dict[str, int] = field(default_factory=dict)
    service_vocab: Dict[str, int] = field(default_factory=dict)

    def fit(self, df: pd.DataFrame) -> "NetworkFeatureExtractor":
        benign = df[df["is_malicious"] == 0] if "is_malicious" in df.columns and (df["is_malicious"] == 0).any() else df

        self.protocol_vocab = {v: i + 1 for i, v in enumerate(sorted(df["protocol"].astype(str).unique()))}
        self.service_vocab = {v: i + 1 for i, v in enumerate(sorted(df["service"].astype(str).unique()))}

        all_lb = np.log1p(benign["bytes_out"].to_numpy(dtype=float))
        all_ld = np.log1p(benign["duration_sec"].to_numpy(dtype=float))
        self.global_bytes_out = (float(np.mean(all_lb)), float(max(0.25, np.std(all_lb))))
        self.global_duration = (float(np.mean(all_ld)), float(max(0.25, np.std(all_ld))))

        self.service_stats = {}
        for svc, grp in benign.groupby("service"):
            lb = np.log1p(grp["bytes_out"].to_numpy(dtype=float))
            ld = np.log1p(grp["duration_sec"].to_numpy(dtype=float))
            self.service_stats[str(svc)] = {
                "bytes_out": (float(np.mean(lb)), float(max(0.25, np.std(lb)))),
                "duration": (float(np.mean(ld)), float(max(0.20, np.std(ld)))),
            }
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        work = df.reset_index(drop=True)
        ts = pd.to_datetime(work["timestamp"])
        hours = ts.dt.hour.to_numpy()

        dur = work["duration_sec"].to_numpy(dtype=float)
        p_in = work["packets_in"].to_numpy(dtype=float)
        p_out = work["packets_out"].to_numpy(dtype=float)
        b_in = work["bytes_in"].to_numpy(dtype=float)
        b_out = work["bytes_out"].to_numpy(dtype=float)
        bps = work["bytes_per_sec"].to_numpy(dtype=float)
        prate = work["packet_rate"].to_numpy(dtype=float)
        dports = work["dst_port"].to_numpy(dtype=float)

        log_b_out = np.log1p(b_out)
        log_dur = np.log1p(dur)

        svc_bytes_z = np.zeros(len(work), dtype=float)
        svc_dur_z = np.zeros(len(work), dtype=float)
        services = work["service"].astype(str).tolist()
        for i, svc in enumerate(services):
            st = self.service_stats.get(svc)
            mb, sb = st["bytes_out"] if st else self.global_bytes_out
            md, sd = st["duration"] if st else self.global_duration
            svc_bytes_z[i] = np.clip((log_b_out[i] - mb) / sb, -5.0, 12.0)
            svc_dur_z[i] = np.clip((log_dur[i] - md) / sd, -5.0, 12.0)

        src_ips = work["src_ip"].astype(str)
        is_ext_src = (~src_ips.str.startswith("10.") & ~src_ips.str.startswith("192.168.")).astype(float).to_numpy()

        return pd.DataFrame(
            {
                "log_duration": log_dur,
                "log_packets_in": np.log1p(p_in),
                "log_packets_out": np.log1p(p_out),
                "log_bytes_in": np.log1p(b_in),
                "log_bytes_out": log_b_out,
                "log_bytes_per_sec": np.log1p(bps),
                "log_packet_rate": np.log1p(prate),
                "byte_asymmetry": np.log1p(b_out) - np.log1p(b_in),
                "bytes_per_packet_out": b_out / np.maximum(1.0, p_out),
                "bytes_per_packet_in": b_in / np.maximum(1.0, p_in),
                "syn_ratio": work["syn_ratio"].to_numpy(dtype=float),
                "rst_ratio": work["rst_ratio"].to_numpy(dtype=float),
                "failed_logins": work["failed_logins"].to_numpy(dtype=float),
                "unique_dst_ports_1m": work["unique_dst_ports_1m"].to_numpy(dtype=float),
                "unique_dst_hosts_1m": work["unique_dst_hosts_1m"].to_numpy(dtype=float),
                "is_privileged_port": (dports <= 1024).astype(float),
                "is_rare_high_port": ((dports >= 4000) & (dports != 8080) & (dports != 8443)).astype(float),
                "is_external_src": is_ext_src,
                "service_bytes_out_z": svc_bytes_z,
                "service_duration_z": svc_dur_z,
                "hour_sin": np.sin(2.0 * np.pi * hours / 24.0),
                "hour_cos": np.cos(2.0 * np.pi * hours / 24.0),
                "protocol_idx": work["protocol"].astype(str).map(lambda x: self.protocol_vocab.get(x, 0)).to_numpy(dtype=float),
                "service_idx": work["service"].astype(str).map(lambda x: self.service_vocab.get(x, 0)).to_numpy(dtype=float),
            }
        )


def detect_suspicious_behaviours(df: pd.DataFrame, feat_df: pd.DataFrame) -> List[List[str]]:
    """Tag human-readable suspicious network behaviors for SOC analysts."""
    syn = feat_df["syn_ratio"].to_numpy()
    rst = feat_df["rst_ratio"].to_numpy()
    prate = df["packet_rate"].to_numpy()
    u_ports = feat_df["unique_dst_ports_1m"].to_numpy()
    u_hosts = feat_df["unique_dst_hosts_1m"].to_numpy()
    f_logins = feat_df["failed_logins"].to_numpy()
    b_asym = feat_df["byte_asymmetry"].to_numpy()
    svc_bz = feat_df["service_bytes_out_z"].to_numpy()
    svc_dz = feat_df["service_duration_z"].to_numpy()
    services = df["service"].astype(str).tolist()
    dports = df["dst_port"].to_numpy()

    tags_all: List[List[str]] = []
    for i in range(len(df)):
        tags: List[str] = []
        if syn[i] >= 0.70 and prate[i] >= 150.0:
            tags.append("SYN_FLOOD_BURST")
        if u_ports[i] >= 8 or (rst[i] >= 0.40 and u_ports[i] >= 4):
            tags.append("VERTICAL_PORT_SCAN")
        if u_hosts[i] >= 6:
            tags.append("HORIZONTAL_LATERAL_SWEEP")
        if f_logins[i] >= 3:
            tags.append("AUTH_BRUTE_FORCE")
        if b_asym[i] >= 2.2 and svc_bz[i] >= 1.8:
            tags.append("OUTBOUND_EXFIL_SPIKE")
        if services[i] == "dns" and (svc_bz[i] >= 2.5 or svc_dz[i] >= 2.5):
            tags.append("DNS_TUNNEL_PAYLOAD_ANOMALY")
        if int(dports[i]) in {4444, 9001} or (services[i] == "other" and b_asym[i] >= 1.2):
            tags.append("C2_BEACON_PROFILE")
        tags_all.append(tags)
    return tags_all
