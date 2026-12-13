# 🛡️ CyberSentinel AI — Intelligent Network Intrusion Detection

**Machine Learning + Cybersecurity + Anomaly Detection**

CyberSentinel AI is an intelligent network intrusion detection and SOC security analytics platform that analyzes network flow datasets, identifies suspicious network behaviors, classifies benign vs malicious traffic, detects previously unseen (zero-day) attacks using unsupervised deep learning anomaly detection, generates calibrated Threat Severity Scores (`0–100`), and displays actionable security analytics on an interactive dashboard.

---

## ✨ Key Capabilities

1. **Network Traffic Analysis & Ingestion**
   - Simulates `18,000` multi-protocol network flows (`TCP`, `UDP`, `HTTP`, `HTTPS`, `DNS`, `SSH`) covering benign traffic, 5 known attack categories (`DOS_SYN_FLOOD`, `PORT_SCAN_RECON`, `BRUTE_FORCE_AUTH`, `BOTNET_C2_BEACON`, `DATA_EXFILTRATION`), and **2 held-out zero-day attack typologies** (`UNSEEN_DNS_TUNNELING`, `UNSEEN_LATERAL_SMB_WORM`).
   - Includes a schema normalizer (`load_and_normalize_network_csv`) for analyzing custom uploaded flow CSVs.
2. **Suspicious Network Behaviour Identification**
   - Learns benign per-service baselines (`service_bytes_out_z`, `service_duration_z`) and extracts flow ratios (`byte_asymmetry`, `syn_ratio`, `rst_ratio`, `packet_rate`, `unique_dst_ports_1m`, `unique_dst_hosts_1m`).
   - Flags concrete cybersecurity behavior tags (`SYN_FLOOD_BURST`, `VERTICAL_PORT_SCAN`, `HORIZONTAL_LATERAL_SWEEP`, `AUTH_BRUTE_FORCE`, `OUTBOUND_EXFIL_SPIKE`, `DNS_TUNNEL_PAYLOAD_ANOMALY`, `C2_BEACON_PROFILE`).
3. **Dual-Engine Intrusion & Zero-Day Anomaly Detection**
   - **Supervised ML (`NetworkIntrusionClassifier`)**: Native LightGBM GBDT (binary + multi-class attack classifier) + PyTorch `IntrusionMLPNet`.
   - **Unsupervised Deep Anomaly Detection (`NetworkAnomalyDetector`)**: PyTorch Deep Autoencoder (`TrafficAutoencoderNet`) + Pure-NumPy Isolation Forest trained **exclusively on benign traffic** to catch novel zero-day intrusions.
4. **Threat Severity Scoring & SOC Dashboard**
   - Combines ML probability, Deep Anomaly score, and behavioral signatures into a calibrated **Threat Severity Score (`0–100`)**, threat level (`LOW`, `MEDIUM`, `HIGH`, `CRITICAL`), and recommended SOC mitigation actions.
   - **Streamlit SOC Dashboard** & **FastAPI REST API** (`/health`, `/inspect`, `/analyze-batch`, `/threats/top`, `/metrics`).

---

## 📊 Observed Evaluation Results (Held-Out + Zero-Day Split)

Evaluated on `4,500` held-out network flows (`3,500` benign, `1,000` malicious including `555` zero-day unseen attack flows never shown during supervised training):

| Model Engine | ROC-AUC | PR-AUC | Precision | Recall | F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Supervised ML (LightGBM + MLP)** | 0.9665 | 0.9615 | 1.0000 | 0.5270 | 0.6902 |
| **Deep Anomaly (Autoencoder + IsoForest)** | 0.9999 | 0.9998 | 0.9497 | 1.0000 | 0.9742 |
| **CyberSentinel Hybrid** | **1.0000** | **1.0000** | **0.9950** | **1.0000** | **0.9975** |

### Zero-Day Unseen Attack Benchmark (`555` held-out unseen intrusion flows)
- **Supervised ML Alone Recall**: `14.77%`
- **Deep Anomaly Detector Recall**: **`100.00%`**
- **CyberSentinel Hybrid Recall (`HIGH` / `MEDIUM` Threat)**: **`100.00%`** (with only `5` false positives across `3,500` benign test flows).

---

## 🚀 Quick Start

### 1. Create Virtual Environment & Install Dependencies
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Run Training, Evaluation & Threat Feed Generation
```bash
python scripts/run_pipeline.py
```

### 3. Launch the Interactive SOC Security Analytics Dashboard
```bash
streamlit run cybersentinel/dashboard/app.py
```

### 4. Launch the FastAPI Intrusion Detection Service
```bash
uvicorn cybersentinel.api.server:app --reload --port 8002
```
Interactive API docs are available at `http://127.0.0.1:8002/docs`.

### 5. Run Automated Tests
```bash
pytest -v
```

---

## 📁 Project Structure

```
cybersentinel/
├── config.py                  # Protocols, attack categories, threat thresholds
├── pipeline.py                # End-to-end training, zero-day evaluation & scoring
├── data/
│   ├── simulator.py           # Network traffic simulator (benign, known & zero-day attacks)
│   └── loader.py              # CSV flow ingestion, normalization & traffic summary
├── features/
│   └── network_features.py    # Service baseline residuals, flow features & behavior tags
├── models/
│   ├── intrusion_classifier.py# Native LightGBM + PyTorch MLP intrusion classifier
│   ├── anomaly_detector.py    # PyTorch Deep Autoencoder + Isolation Forest (benign-only fit)
│   └── threat_scorer.py       # Hybrid Threat Severity Score [0..100] & SOC actions
├── utils/
│   └── math_utils.py          # Pure-NumPy scalers, Isolation Forest & binary metrics
├── api/
│   └── server.py              # FastAPI REST endpoints
└── dashboard/
    └── app.py                 # Streamlit SOC security analytics & live flow inspector
scripts/
└── run_pipeline.py            # CLI training & benchmark runner
tests/
└── test_cybersentinel.py      # Unit & integration tests (simulator, zero-day, FastAPI)
```

---

## 📄 License
MIT License — see [LICENSE](LICENSE).
