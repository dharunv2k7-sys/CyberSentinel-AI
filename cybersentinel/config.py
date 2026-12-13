"""Central configuration for CyberSentinel AI."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
ARTIFACTS_DIR = BASE_DIR / "artifacts"

PROTOCOLS = ["TCP", "UDP", "ICMP", "HTTP", "HTTPS", "DNS", "SSH"]
SERVICES = ["http", "https", "dns", "ssh", "ftp", "smtp", "rdp", "smb", "other"]
ATTACK_CATEGORIES = [
    "BENIGN",
    "DOS_SYN_FLOOD",
    "PORT_SCAN_RECON",
    "BRUTE_FORCE_AUTH",
    "BOTNET_C2_BEACON",
    "DATA_EXFILTRATION",
    "UNSEEN_DNS_TUNNELING",
    "UNSEEN_LATERAL_SMB_WORM",
]


@dataclass
class CyberSentinelConfig:
    """Configuration for traffic simulation, models, and threat scoring."""

    random_seed: int = 42
    n_flows: int = 18000
    malicious_ratio: float = 0.14
    test_size: float = 0.25
    unseen_attack_types: List[str] = field(
        default_factory=lambda: ["UNSEEN_DNS_TUNNELING", "UNSEEN_LATERAL_SMB_WORM"]
    )

    # Autoencoder hyperparameters
    ae_epochs: int = 24
    ae_batch_size: int = 256
    ae_lr: float = 1e-3

    # Threat severity thresholds (0..100)
    severity_medium: float = 35.0
    severity_high: float = 65.0
    severity_critical: float = 85.0
