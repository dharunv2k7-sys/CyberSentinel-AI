"""Realistic network traffic flow simulator with benign, known attack, and unseen zero-day traffic."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Dict, List

import numpy as np
import pandas as pd

from cybersentinel.config import CyberSentinelConfig


INTERNAL_IPS = [f"10.0.{sub}.{host}" for sub in range(1, 5) for host in range(10, 45)]
EXTERNAL_BENIGN_IPS = [f"198.18.{sub}.{host}" for sub in range(1, 6) for host in range(10, 35)]
ATTACKER_IPS = [f"203.0.113.{i}" for i in range(10, 45)] + [f"198.51.100.{i}" for i in range(5, 30)]


def generate_network_traffic(cfg: CyberSentinelConfig | None = None) -> pd.DataFrame:
    """Generate a realistic multi-protocol network flow dataset with benign traffic,
    5 known intrusion categories, and 2 held-out zero-day attack typologies.
    """
    c = cfg or CyberSentinelConfig()
    rng = np.random.default_rng(c.random_seed)
    start_time = datetime(2026, 2, 1, 0, 0, 0)
    total_hours = 72

    n_mal = int(c.n_flows * c.malicious_ratio)
    n_benign = c.n_flows - n_mal
    rows: List[Dict] = []

    # 1. Benign Traffic across full 72-hour window
    benign_profiles = [
        ("HTTPS", "https", 443, 0.35),
        ("HTTP", "http", 80, 0.20),
        ("DNS", "dns", 53, 0.22),
        ("SSH", "ssh", 22, 0.08),
        ("TCP", "smtp", 25, 0.08),
        ("TCP", "ftp", 21, 0.07),
    ]
    prof_probs = [p[3] for p in benign_profiles]

    for _ in range(n_benign):
        prof = benign_profiles[int(rng.choice(len(benign_profiles), p=prof_probs))]
        proto, svc, dst_port, _ = prof
        hour_off = float(rng.uniform(0, total_hours))
        ts = start_time + timedelta(hours=hour_off)

        src_ip = str(rng.choice(INTERNAL_IPS))
        dst_ip = str(rng.choice(EXTERNAL_BENIGN_IPS if svc in {"http", "https", "smtp", "dns"} else INTERNAL_IPS))
        src_port = int(rng.integers(32768, 61000))

        if svc == "dns":
            dur = float(np.round(rng.uniform(0.02, 0.35), 3))
            p_in, p_out = int(rng.integers(1, 3)), int(rng.integers(1, 3))
            b_in = int(rng.integers(90, 420))
            b_out = int(rng.integers(60, 220))
            syn_r, rst_r, flags = 0.0, 0.0, "NONE"
        elif svc in {"https", "http"}:
            dur = float(np.round(rng.exponential(3.2) + 0.1, 3))
            p_in = int(rng.integers(6, 55))
            p_out = int(rng.integers(4, 30))
            b_in = int(p_in * rng.integers(350, 1200))
            b_out = int(p_out * rng.integers(120, 480))
            syn_r = float(np.round(rng.uniform(0.04, 0.16), 3))
            rst_r = float(np.round(rng.uniform(0.0, 0.04), 3))
            flags = "PSH_ACK"
        else:
            dur = float(np.round(rng.exponential(8.0) + 0.4, 3))
            p_in = int(rng.integers(8, 45))
            p_out = int(rng.integers(6, 40))
            b_in = int(p_in * rng.integers(180, 750))
            b_out = int(p_out * rng.integers(140, 620))
            syn_r = float(np.round(rng.uniform(0.05, 0.15), 3))
            rst_r = float(np.round(rng.uniform(0.0, 0.05), 3))
            flags = "ACK"

        tot_b = b_in + b_out
        tot_p = p_in + p_out
        rows.append(
            {
                "timestamp": ts,
                "src_ip": src_ip,
                "dst_ip": dst_ip,
                "src_port": src_port,
                "dst_port": dst_port,
                "protocol": proto,
                "service": svc,
                "tcp_flags": flags,
                "duration_sec": dur,
                "packets_in": p_in,
                "packets_out": p_out,
                "bytes_in": b_in,
                "bytes_out": b_out,
                "syn_ratio": syn_r,
                "rst_ratio": rst_r,
                "failed_logins": 0,
                "unique_dst_ports_1m": int(rng.choice([1, 1, 1, 2])),
                "unique_dst_hosts_1m": int(rng.choice([1, 1, 2])),
                "bytes_per_sec": round(tot_b / max(0.05, dur), 2),
                "packet_rate": round(tot_p / max(0.05, dur), 2),
                "is_malicious": 0,
                "attack_category": "BENIGN",
            }
        )

    # 2. Known Attack Traffic (distributed across hours 0..71)
    n_known = int(n_mal * 0.78)
    n_unseen = n_mal - n_known
    n_dos = max(15, int(n_known * 0.24))
    n_scan = max(15, int(n_known * 0.22))
    n_brute = max(15, int(n_known * 0.20))
    n_c2 = max(12, int(n_known * 0.17))
    n_exfil = max(10, n_known - (n_dos + n_scan + n_brute + n_c2))

    # 2a. DOS_SYN_FLOOD
    for _ in range(n_dos):
        ts = start_time + timedelta(hours=float(rng.uniform(0, total_hours)))
        dur = float(np.round(rng.uniform(0.02, 0.45), 3))
        p_out = int(rng.integers(120, 950))
        p_in = int(rng.integers(0, 8))
        b_out, b_in = p_out * 60, p_in * 60
        rows.append(
            {
                "timestamp": ts,
                "src_ip": str(rng.choice(ATTACKER_IPS)),
                "dst_ip": str(rng.choice(INTERNAL_IPS[:10])),
                "src_port": int(rng.integers(1024, 65000)),
                "dst_port": int(rng.choice([80, 443])),
                "protocol": "TCP",
                "service": "http",
                "tcp_flags": "SYN",
                "duration_sec": dur,
                "packets_in": p_in,
                "packets_out": p_out,
                "bytes_in": b_in,
                "bytes_out": b_out,
                "syn_ratio": float(np.round(rng.uniform(0.84, 0.99), 3)),
                "rst_ratio": float(np.round(rng.uniform(0.0, 0.08), 3)),
                "failed_logins": 0,
                "unique_dst_ports_1m": 1,
                "unique_dst_hosts_1m": 1,
                "bytes_per_sec": round((b_in + b_out) / max(0.05, dur), 2),
                "packet_rate": round((p_in + p_out) / max(0.05, dur), 2),
                "is_malicious": 1,
                "attack_category": "DOS_SYN_FLOOD",
            }
        )

    # 2b. PORT_SCAN_RECON
    for _ in range(n_scan):
        ts = start_time + timedelta(hours=float(rng.uniform(0, total_hours)))
        dur = float(np.round(rng.uniform(0.1, 2.5), 3))
        p_out = int(rng.integers(18, 90))
        p_in = int(rng.integers(6, 45))
        b_out, b_in = p_out * 64, p_in * 60
        rows.append(
            {
                "timestamp": ts,
                "src_ip": str(rng.choice(ATTACKER_IPS)),
                "dst_ip": str(rng.choice(INTERNAL_IPS[:20])),
                "src_port": int(rng.integers(30000, 64000)),
                "dst_port": int(rng.integers(20, 9000)),
                "protocol": "TCP",
                "service": "other",
                "tcp_flags": "RST",
                "duration_sec": dur,
                "packets_in": p_in,
                "packets_out": p_out,
                "bytes_in": b_in,
                "bytes_out": b_out,
                "syn_ratio": float(np.round(rng.uniform(0.35, 0.65), 3)),
                "rst_ratio": float(np.round(rng.uniform(0.45, 0.88), 3)),
                "failed_logins": 0,
                "unique_dst_ports_1m": int(rng.integers(16, 85)),
                "unique_dst_hosts_1m": int(rng.integers(1, 5)),
                "bytes_per_sec": round((b_in + b_out) / max(0.05, dur), 2),
                "packet_rate": round((p_in + p_out) / max(0.05, dur), 2),
                "is_malicious": 1,
                "attack_category": "PORT_SCAN_RECON",
            }
        )

    # 2c. BRUTE_FORCE_AUTH
    for _ in range(n_brute):
        ts = start_time + timedelta(hours=float(rng.uniform(0, total_hours)))
        svc_choice = str(rng.choice(["ssh", "ftp", "rdp"]))
        dport = 22 if svc_choice == "ssh" else 21 if svc_choice == "ftp" else 3389
        dur = float(np.round(rng.uniform(4.0, 28.0), 3))
        p_out, p_in = int(rng.integers(25, 80)), int(rng.integers(20, 75))
        b_out, b_in = p_out * 140, p_in * 110
        rows.append(
            {
                "timestamp": ts,
                "src_ip": str(rng.choice(ATTACKER_IPS)),
                "dst_ip": str(rng.choice(INTERNAL_IPS[:15])),
                "src_port": int(rng.integers(35000, 62000)),
                "dst_port": dport,
                "protocol": "SSH" if svc_choice == "ssh" else "TCP",
                "service": svc_choice,
                "tcp_flags": "PSH_ACK",
                "duration_sec": dur,
                "packets_in": p_in,
                "packets_out": p_out,
                "bytes_in": b_in,
                "bytes_out": b_out,
                "syn_ratio": float(np.round(rng.uniform(0.10, 0.25), 3)),
                "rst_ratio": float(np.round(rng.uniform(0.05, 0.20), 3)),
                "failed_logins": int(rng.integers(6, 28)),
                "unique_dst_ports_1m": 1,
                "unique_dst_hosts_1m": 1,
                "bytes_per_sec": round((b_in + b_out) / max(0.05, dur), 2),
                "packet_rate": round((p_in + p_out) / max(0.05, dur), 2),
                "is_malicious": 1,
                "attack_category": "BRUTE_FORCE_AUTH",
            }
        )

    # 2d. BOTNET_C2_BEACON
    for _ in range(n_c2):
        ts = start_time + timedelta(hours=float(rng.uniform(0, total_hours)))
        dur = float(np.round(rng.uniform(1.5, 6.0), 3))
        p_out, p_in = int(rng.integers(4, 12)), int(rng.integers(2, 6))
        b_out, b_in = int(rng.integers(1400, 4200)), int(rng.integers(180, 650))
        rows.append(
            {
                "timestamp": ts,
                "src_ip": str(rng.choice(INTERNAL_IPS[5:15])),
                "dst_ip": str(rng.choice(ATTACKER_IPS)),
                "src_port": int(rng.integers(40000, 64000)),
                "dst_port": int(rng.choice([4444, 8443, 9001])),
                "protocol": "TCP",
                "service": "other",
                "tcp_flags": "PSH_ACK",
                "duration_sec": dur,
                "packets_in": p_in,
                "packets_out": p_out,
                "bytes_in": b_in,
                "bytes_out": b_out,
                "syn_ratio": float(np.round(rng.uniform(0.12, 0.25), 3)),
                "rst_ratio": 0.0,
                "failed_logins": 0,
                "unique_dst_ports_1m": 1,
                "unique_dst_hosts_1m": 1,
                "bytes_per_sec": round((b_in + b_out) / max(0.05, dur), 2),
                "packet_rate": round((p_in + p_out) / max(0.05, dur), 2),
                "is_malicious": 1,
                "attack_category": "BOTNET_C2_BEACON",
            }
        )

    # 2e. DATA_EXFILTRATION
    for _ in range(n_exfil):
        ts = start_time + timedelta(hours=float(rng.uniform(0, total_hours)))
        dur = float(np.round(rng.uniform(25.0, 140.0), 3))
        p_out, p_in = int(rng.integers(180, 650)), int(rng.integers(20, 80))
        b_out = int(p_out * rng.integers(1100, 1450))
        b_in = int(p_in * rng.integers(80, 180))
        rows.append(
            {
                "timestamp": ts,
                "src_ip": str(rng.choice(INTERNAL_IPS[:12])),
                "dst_ip": str(rng.choice(ATTACKER_IPS)),
                "src_port": int(rng.integers(42000, 64000)),
                "dst_port": int(rng.choice([443, 8080, 21])),
                "protocol": "HTTPS",
                "service": "https",
                "tcp_flags": "PSH_ACK",
                "duration_sec": dur,
                "packets_in": p_in,
                "packets_out": p_out,
                "bytes_in": b_in,
                "bytes_out": b_out,
                "syn_ratio": 0.03,
                "rst_ratio": 0.0,
                "failed_logins": 0,
                "unique_dst_ports_1m": 1,
                "unique_dst_hosts_1m": 1,
                "bytes_per_sec": round((b_in + b_out) / max(0.05, dur), 2),
                "packet_rate": round((p_in + p_out) / max(0.05, dur), 2),
                "is_malicious": 1,
                "attack_category": "DATA_EXFILTRATION",
            }
        )

    # 3. Held-Out Zero-Day / Unseen Attack Categories (strictly in last 22% of timeline: hours 56..71)
    n_dns_tun = n_unseen // 2
    n_smb_worm = n_unseen - n_dns_tun

    # 3a. UNSEEN_DNS_TUNNELING: covert DNS exfiltration (port 53, service=dns, normal flags,
    # zero failed logins, zero port scan, but huge anomalous DNS payload & duration)
    for _ in range(n_dns_tun):
        ts = start_time + timedelta(hours=float(rng.uniform(56.0, total_hours)))
        dur = float(np.round(rng.uniform(35.0, 95.0), 3))
        p_out, p_in = int(rng.integers(45, 110)), int(rng.integers(40, 105))
        b_out = int(p_out * rng.integers(320, 510))
        b_in = int(p_in * rng.integers(140, 280))
        rows.append(
            {
                "timestamp": ts,
                "src_ip": str(rng.choice(INTERNAL_IPS)),
                "dst_ip": str(rng.choice(EXTERNAL_BENIGN_IPS[:5])),
                "src_port": int(rng.integers(38000, 62000)),
                "dst_port": 53,
                "protocol": "DNS",
                "service": "dns",
                "tcp_flags": "NONE",
                "duration_sec": dur,
                "packets_in": p_in,
                "packets_out": p_out,
                "bytes_in": b_in,
                "bytes_out": b_out,
                "syn_ratio": 0.0,
                "rst_ratio": 0.0,
                "failed_logins": 0,
                "unique_dst_ports_1m": 1,
                "unique_dst_hosts_1m": 1,
                "bytes_per_sec": round((b_in + b_out) / max(0.05, dur), 2),
                "packet_rate": round((p_in + p_out) / max(0.05, dur), 2),
                "is_malicious": 1,
                "attack_category": "UNSEEN_DNS_TUNNELING",
            }
        )

    # 3b. UNSEEN_LATERAL_SMB_WORM: internal lateral host sweep over SMB port 445
    for _ in range(n_smb_worm):
        ts = start_time + timedelta(hours=float(rng.uniform(56.0, total_hours)))
        dur = float(np.round(rng.uniform(2.0, 12.0), 3))
        p_out, p_in = int(rng.integers(22, 65)), int(rng.integers(15, 45))
        b_out, b_in = int(p_out * rng.integers(420, 820)), int(p_in * rng.integers(180, 400))
        rows.append(
            {
                "timestamp": ts,
                "src_ip": str(rng.choice(INTERNAL_IPS[:15])),
                "dst_ip": str(rng.choice(INTERNAL_IPS[15:])),
                "src_port": int(rng.integers(41000, 63000)),
                "dst_port": 445,
                "protocol": "TCP",
                "service": "smb",
                "tcp_flags": "PSH_ACK",
                "duration_sec": dur,
                "packets_in": p_in,
                "packets_out": p_out,
                "bytes_in": b_in,
                "bytes_out": b_out,
                "syn_ratio": float(np.round(rng.uniform(0.18, 0.35), 3)),
                "rst_ratio": float(np.round(rng.uniform(0.08, 0.25), 3)),
                "failed_logins": 0,
                "unique_dst_ports_1m": 1,
                "unique_dst_hosts_1m": int(rng.integers(9, 26)),
                "bytes_per_sec": round((b_in + b_out) / max(0.05, dur), 2),
                "packet_rate": round((p_in + p_out) / max(0.05, dur), 2),
                "is_malicious": 1,
                "attack_category": "UNSEEN_LATERAL_SMB_WORM",
            }
        )

    df = pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)
    df.insert(0, "flow_id", [f"FLOW_{i:06d}" for i in range(len(df))])
    df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.strftime("%Y-%m-%dT%H:%M:%S")
    return df
