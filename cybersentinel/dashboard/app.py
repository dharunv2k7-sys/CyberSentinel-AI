"""CyberSentinel AI — Interactive SOC Security Analytics & Intrusion Dashboard."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from cybersentinel.config import ARTIFACTS_DIR, DATA_DIR
from cybersentinel.data.loader import load_and_normalize_network_csv
from cybersentinel.pipeline import CyberSentinelPipeline


st.set_page_config(
    page_title="CyberSentinel AI | Network Intrusion Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .cs-header {
        background: linear-gradient(135deg, #090d16 0%, #1e1b4b 50%, #3b0764 100%);
        padding: 1.35rem 1.8rem;
        border-radius: 14px;
        border: 1px solid #4c1d95;
        margin-bottom: 1.2rem;
    }
    .cs-header h1 { color: #f8fafc; margin: 0; font-size: 1.9rem; }
    .cs-header p { color: #c4b5fd; margin: 0.35rem 0 0 0; font-size: 0.98rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_or_train_pipeline() -> CyberSentinelPipeline:
    if (ARTIFACTS_DIR / "cybersentinel_pipeline.joblib").exists():
        return CyberSentinelPipeline.load(ARTIFACTS_DIR)
    return CyberSentinelPipeline.train_and_evaluate(save_artifacts=True)


@st.cache_data
def load_scored_flows(_pipeline: CyberSentinelPipeline) -> pd.DataFrame:
    scored_path = DATA_DIR / "scored_network_flows.csv"
    if scored_path.exists():
        return pd.read_csv(scored_path)
    raw_path = DATA_DIR / "network_flows.csv"
    if raw_path.exists():
        return _pipeline.score_dataframe(pd.read_csv(raw_path))
    from cybersentinel.data.simulator import generate_network_traffic

    return _pipeline.score_dataframe(generate_network_traffic(_pipeline.config))


def main() -> None:
    st.markdown(
        """
        <div class="cs-header">
            <h1>🛡️ CyberSentinel AI — Intelligent Network Intrusion Detection</h1>
            <p>SOC Security Analytics | Supervised ML (LightGBM + MLP) + Zero-Day Deep Autoencoder &amp; Isolation Forest Anomaly Detection</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    pipeline = load_or_train_pipeline()
    scored_df = load_scored_flows(pipeline)
    report = pipeline.metrics_report

    with st.sidebar:
        st.header("🔍 Packet / Flow Controls")
        uploaded_csv = st.file_uploader("Upload Network Traffic CSV", type=["csv"])
        if uploaded_csv is not None:
            try:
                custom_df = load_and_normalize_network_csv(uploaded_csv)
                scored_df = pipeline.score_dataframe(custom_df)
                st.success(f"Analyzed {len(scored_df):,} uploaded network flows.")
            except Exception as exc:
                st.error(f"Could not parse network CSV: {exc}")

        min_sev = st.slider("Threat Feed Severity Filter", 0, 95, 65, 5)
        if st.button("🔄 Retrain Intrusion Models"):
            st.cache_resource.clear()
            st.cache_data.clear()
            CyberSentinelPipeline.train_and_evaluate(save_artifacts=True)
            st.rerun()

    # Executive SOC KPIs
    total_flows = len(scored_df)
    mal_count = int((scored_df["predicted_label"] == "MALICIOUS").sum())
    crit_count = int((scored_df["threat_level"] == "CRITICAL").sum())
    mean_sev = float(scored_df["threat_severity_score"].mean())
    hyb_auc = report["models"]["cybersentinel_hybrid"]["roc_auc"]
    zero_day_rec = report["zero_day_benchmark"].get("hybrid_high_threat_recall", 0.0)

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Network Flows Analyzed", f"{total_flows:,}")
    k2.metric("Malicious Flows Flagged", f"{mal_count:,}", f"{crit_count:,} critical")
    k3.metric("Mean Threat Severity", f"{mean_sev:.1f} / 100")
    k4.metric("Hybrid ROC-AUC", f"{hyb_auc:.4f}")
    k5.metric("Zero-Day Unseen Recall", f"{zero_day_rec:.1%}")

    tab1, tab2, tab3 = st.tabs(
        [
            "📊 SOC Security Analytics & Behaviours",
            "🧠 Intrusion ML & Zero-Day Anomaly Benchmark",
            "⚡ Live Flow Threat Inspector & Export",
        ]
    )

    with tab1:
        c1, c2 = st.columns(2)
        with c1:
            cat_counts = (
                scored_df[scored_df["predicted_label"] == "MALICIOUS"]["predicted_attack_category"]
                .value_counts()
                .reset_index()
            )
            cat_counts.columns = ["Attack Category", "Flows"]
            fig_cat = px.bar(
                cat_counts,
                x="Flows",
                y="Attack Category",
                orientation="h",
                color="Flows",
                color_continuous_scale="Reds",
                title="Detected Intrusion Categories",
                template="plotly_dark",
            )
            st.plotly_chart(fig_cat, use_container_width=True)

        with c2:
            temp = scored_df.copy()
            temp["hour_bucket"] = pd.to_datetime(temp["timestamp"]).dt.floor("2h")
            timeline = temp.groupby(["hour_bucket", "predicted_label"]).size().reset_index(name="flows")
            fig_tl = px.area(
                timeline,
                x="hour_bucket",
                y="flows",
                color="predicted_label",
                color_discrete_map={"BENIGN": "#22c55e", "MALICIOUS": "#ef4444"},
                title="Network Traffic Timeline: Benign vs Malicious",
                template="plotly_dark",
            )
            st.plotly_chart(fig_tl, use_container_width=True)

        c3, c4 = st.columns(2)
        with c3:
            beh_counts = {}
            for b_str in scored_df["suspicious_behaviours"].astype(str):
                if b_str != "NONE":
                    for tag in b_str.split("; "):
                        beh_counts[tag] = beh_counts.get(tag, 0) + 1
            beh_df = pd.DataFrame(sorted(beh_counts.items(), key=lambda x: x[1], reverse=True), columns=["Behaviour", "Count"])
            if not beh_df.empty:
                fig_beh = px.bar(
                    beh_df,
                    x="Count",
                    y="Behaviour",
                    orientation="h",
                    color="Count",
                    color_continuous_scale="OrRd",
                    title="Suspicious Network Behaviours Identified",
                    template="plotly_dark",
                )
                st.plotly_chart(fig_beh, use_container_width=True)
            else:
                st.info("No suspicious behaviors flagged in current view.")

        with c4:
            top_talkers = (
                scored_df[scored_df["threat_severity_score"] >= min_sev]
                .groupby("src_ip")["threat_severity_score"]
                .agg(["count", "mean"])
                .reset_index()
                .sort_values("count", ascending=False)
                .head(12)
            )
            if not top_talkers.empty:
                fig_ip = px.bar(
                    top_talkers,
                    x="src_ip",
                    y="count",
                    color="mean",
                    color_continuous_scale="YlOrRd",
                    title=f"Top Threat Source IPs (Severity >= {min_sev})",
                    template="plotly_dark",
                )
                st.plotly_chart(fig_ip, use_container_width=True)
            else:
                st.info("No source IPs exceed the selected severity threshold.")

        st.subheader(f"High-Severity Threat Feed (Severity >= {min_sev})")
        feed = scored_df[scored_df["threat_severity_score"] >= min_sev].sort_values("threat_severity_score", ascending=False).head(30)
        st.dataframe(
            feed[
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
            ],
            use_container_width=True,
        )

    with tab2:
        st.subheader("Model Comparison on Held-Out Network Traffic")
        models_df = pd.DataFrame(
            [
                {"Model": k.replace("_", " ").title(), **{m: v for m, v in vals.items() if m != "confusion_matrix"}}
                for k, vals in report["models"].items()
            ]
        )
        st.dataframe(models_df, use_container_width=True)

        m1, m2 = st.columns(2)
        with m1:
            melted = models_df.melt(id_vars="Model", value_vars=["roc_auc", "pr_auc", "precision", "recall", "f1"])
            fig_m = px.bar(
                melted,
                x="variable",
                y="value",
                color="Model",
                barmode="group",
                title="Intrusion Detection Performance Metrics",
                template="plotly_dark",
            )
            st.plotly_chart(fig_m, use_container_width=True)

        with m2:
            if report.get("by_attack_category"):
                bc_df = pd.DataFrame([{"Category": k, **v} for k, v in report["by_attack_category"].items()])
                fig_bc = px.bar(
                    bc_df,
                    x="Category",
                    y=["avg_severity", "detected_rate"],
                    title="Detection Rate & Mean Threat Severity by Attack Category",
                    template="plotly_dark",
                )
                st.plotly_chart(fig_bc, use_container_width=True)

        st.subheader("Zero-Day Unseen Attack Benchmark (DNS Tunneling & Lateral SMB Worm)")
        zd = report.get("zero_day_benchmark", {})
        z1, z2, z3, z4 = st.columns(4)
        z1.metric("Held-Out Unseen Flows", zd.get("count", 0))
        z2.metric("Supervised ML Alone", f"{zd.get('supervised_ml_recall', 0.0):.1%}")
        z3.metric("Deep Anomaly Detector", f"{zd.get('deep_anomaly_recall', 0.0):.1%}")
        z4.metric("CyberSentinel Hybrid", f"{zd.get('hybrid_high_threat_recall', 0.0):.1%}")

        f1, f2 = st.columns(2)
        with f1:
            imp = pd.DataFrame(list(report.get("feature_importances", {}).items())[:12], columns=["Feature", "Importance"])
            fig_imp = px.bar(
                imp.iloc[::-1],
                x="Importance",
                y="Feature",
                orientation="h",
                title="Top Network Traffic Feature Importances",
                template="plotly_dark",
            )
            st.plotly_chart(fig_imp, use_container_width=True)

        with f2:
            losses = report.get("autoencoder_loss", [])
            if losses:
                fig_l = px.line(
                    x=list(range(1, len(losses) + 1)),
                    y=losses,
                    markers=True,
                    labels={"x": "Epoch", "y": "Reconstruction Loss"},
                    title="Benign Traffic Deep Autoencoder Convergence",
                    template="plotly_dark",
                )
                st.plotly_chart(fig_l, use_container_width=True)

    with tab3:
        st.subheader("Real-Time Network Flow Threat Inspector")
        presets = {
            "Benign HTTPS Browsing": {
                "src_ip": "10.0.1.24",
                "dst_ip": "198.18.2.15",
                "dst_port": 443,
                "protocol": "HTTPS",
                "service": "https",
                "tcp_flags": "PSH_ACK",
                "duration_sec": 2.4,
                "packets_in": 28,
                "packets_out": 14,
                "bytes_in": 18500,
                "bytes_out": 2400,
                "syn_ratio": 0.08,
                "rst_ratio": 0.0,
                "failed_logins": 0,
                "unique_dst_ports_1m": 1,
                "unique_dst_hosts_1m": 1,
            },
            "SYN Flood DoS Attack": {
                "src_ip": "203.0.113.19",
                "dst_ip": "10.0.1.10",
                "dst_port": 80,
                "protocol": "TCP",
                "service": "http",
                "tcp_flags": "SYN",
                "duration_sec": 0.12,
                "packets_in": 2,
                "packets_out": 640,
                "bytes_in": 120,
                "bytes_out": 38400,
                "syn_ratio": 0.96,
                "rst_ratio": 0.01,
                "failed_logins": 0,
                "unique_dst_ports_1m": 1,
                "unique_dst_hosts_1m": 1,
            },
            "Vertical Port Scan Recon": {
                "src_ip": "198.51.100.14",
                "dst_ip": "10.0.2.18",
                "dst_port": 3306,
                "protocol": "TCP",
                "service": "other",
                "tcp_flags": "RST",
                "duration_sec": 0.8,
                "packets_in": 18,
                "packets_out": 48,
                "bytes_in": 1080,
                "bytes_out": 3072,
                "syn_ratio": 0.45,
                "rst_ratio": 0.72,
                "failed_logins": 0,
                "unique_dst_ports_1m": 45,
                "unique_dst_hosts_1m": 2,
            },
            "Zero-Day DNS Tunneling Exfiltration": {
                "src_ip": "10.0.3.22",
                "dst_ip": "198.18.1.12",
                "dst_port": 53,
                "protocol": "DNS",
                "service": "dns",
                "tcp_flags": "NONE",
                "duration_sec": 68.0,
                "packets_in": 82,
                "packets_out": 90,
                "bytes_in": 16500,
                "bytes_out": 39500,
                "syn_ratio": 0.0,
                "rst_ratio": 0.0,
                "failed_logins": 0,
                "unique_dst_ports_1m": 1,
                "unique_dst_hosts_1m": 1,
            },
        }

        preset_name = st.selectbox("Load Network Flow Scenario", list(presets.keys()))
        p = presets[preset_name]

        with st.form("flow_inspect_form"):
            r1, r2, r3, r4 = st.columns(4)
            src_ip = r1.text_input("Source IP", value=p["src_ip"])
            dst_ip = r2.text_input("Destination IP", value=p["dst_ip"])
            dst_port = r3.number_input("Dest Port", 0, 65535, int(p["dst_port"]))
            protocol = r4.selectbox("Protocol", ["TCP", "UDP", "ICMP", "HTTP", "HTTPS", "DNS", "SSH"], index=["TCP", "UDP", "ICMP", "HTTP", "HTTPS", "DNS", "SSH"].index(p["protocol"]))

            r5, r6, r7, r8 = st.columns(4)
            service = r5.selectbox("Service", ["http", "https", "dns", "ssh", "ftp", "smtp", "rdp", "smb", "other"], index=["http", "https", "dns", "ssh", "ftp", "smtp", "rdp", "smb", "other"].index(p["service"]))
            duration = r6.number_input("Duration (sec)", 0.01, 500.0, float(p["duration_sec"]))
            bytes_out = r7.number_input("Bytes Out", 0, 5000000, int(p["bytes_out"]))
            bytes_in = r8.number_input("Bytes In", 0, 5000000, int(p["bytes_in"]))

            r9, r10, r11, r12 = st.columns(4)
            syn_ratio = r9.slider("SYN Ratio", 0.0, 1.0, float(p["syn_ratio"]), 0.01)
            rst_ratio = r10.slider("RST Ratio", 0.0, 1.0, float(p["rst_ratio"]), 0.01)
            failed_logins = r11.number_input("Failed Logins", 0, 100, int(p["failed_logins"]))
            u_ports = r12.number_input("Unique Dst Ports (1m)", 1, 1000, int(p["unique_dst_ports_1m"]))

            submitted = st.form_submit_button("🔍 Inspect Flow")

        if submitted:
            res = pipeline.inspect_single_flow(
                {
                    "src_ip": src_ip,
                    "dst_ip": dst_ip,
                    "dst_port": dst_port,
                    "protocol": protocol,
                    "service": service,
                    "tcp_flags": p["tcp_flags"],
                    "duration_sec": duration,
                    "packets_in": p["packets_in"],
                    "packets_out": p["packets_out"],
                    "bytes_in": bytes_in,
                    "bytes_out": bytes_out,
                    "syn_ratio": syn_ratio,
                    "rst_ratio": rst_ratio,
                    "failed_logins": failed_logins,
                    "unique_dst_ports_1m": u_ports,
                    "unique_dst_hosts_1m": p["unique_dst_hosts_1m"],
                }
            )

            gc1, gc2 = st.columns([1, 1.4])
            with gc1:
                sev = float(res["threat_severity_score"])
                fig_g = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=sev,
                        title={"text": f"Threat Severity ({res['threat_level']})"},
                        gauge={
                            "axis": {"range": [0, 100]},
                            "bar": {"color": "#ef4444" if sev >= 65 else "#f59e0b" if sev >= 35 else "#22c55e"},
                            "steps": [
                                {"range": [0, 35], "color": "#14532d"},
                                {"range": [35, 65], "color": "#78350f"},
                                {"range": [65, 100], "color": "#7f1d1d"},
                            ],
                        },
                    )
                )
                fig_g.update_layout(template="plotly_dark", height=280, margin=dict(l=20, r=20, t=45, b=10))
                st.plotly_chart(fig_g, use_container_width=True)

            with gc2:
                st.markdown(f"### Classification: `{res['predicted_label']}` (`{res['predicted_attack_category']}`)")
                st.write(f"**Mitigation Action:** `{res['mitigation_action']}`")
                st.write(f"**Supervised ML Probability:** `{res['ml_probability']:.2%}`")
                st.write(f"**Deep Anomaly Score (Autoencoder + IsoForest):** `{res['anomaly_score']:.2%}`")
                st.write(f"**Suspicious Behaviours:** `{res['suspicious_behaviours']}`")

        st.divider()
        st.download_button(
            label="📥 Download Scored Security Analytics Report (CSV)",
            data=scored_df.to_csv(index=False).encode("utf-8"),
            file_name="cybersentinel_threat_report.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()
