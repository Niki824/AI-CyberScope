import time
import joblib
import streamlit as st
import pandas as pd
import tldextract
from datetime import datetime
from urllib.parse import urlparse

from live_feature_extraction import live_extract_features
from threat_intel import (
    calculate_shannon_entropy,
    check_typosquatting,
    get_ssl_issuer,
    capture_live_sandbox_screenshot
)

PHISH_HINTS = [
    "login", "verify", "secure", "update", "bank", "account",
    "paypal", "amazon", "microsoft", "auth", "signin", "alert",
    "security", "confirm", "payment", "wallet"
]

rf_model = None
xgb_model = None

try:
    rf_model = joblib.load("models/random_forest_model.pkl")
    xgb_model = joblib.load("models/xgboost_model.pkl")
except Exception as e:
    st.error(f"⚠️ Model Loading Failure: {e}")

st.set_page_config(
    page_title="AI CyberScope | Threat Intelligence Hub",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

if "scan_history" not in st.session_state:
    st.session_state.scan_history = []

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@500;700;900&family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500;700&display=swap');

html, body, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
    background:
        radial-gradient(circle at 10% 10%, rgba(6, 182, 212, 0.05), transparent 40%),
        radial-gradient(circle at 90% 90%, rgba(34, 197, 94, 0.04), transparent 40%),
        #030712 !important;
    color: #f3f4f6 !important;
    font-family: 'Inter', sans-serif;
}

[data-testid="stSidebar"] {
    background-color: #070a13 !important;
    border-right: 1px solid rgba(6, 182, 212, 0.12) !important;
}

.cyber-card {
    background: rgba(11, 17, 34, 0.65);
    border: 1px solid rgba(255, 255, 255, 0.04);
    border-top: 1px solid rgba(6, 182, 212, 0.15);
    border-radius: 16px;
    padding: 24px;
    margin-bottom: 20px;
    backdrop-filter: blur(20px);
    box-shadow: 0 12px 34px rgba(0, 0, 0, 0.35);
    transition: all 0.3s ease;
}

.cyber-card:hover {
    border-top-color: rgba(6, 182, 212, 0.4);
    box-shadow: 0 16px 40px rgba(6, 182, 212, 0.06);
    transform: translateY(-2px);
}

.cyber-title {
    font-family: 'Orbitron', sans-serif;
    font-size: 38px;
    font-weight: 900;
    background: linear-gradient(90deg, #ffffff 30%, #06b6d4 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.cyber-subtitle {
    color: #9ca3af;
    font-size: 14px;
    margin-top: 4px;
}

.metric-container {
    text-align: center;
}

.metric-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    color: #6b7280;
    letter-spacing: 1.5px;
    text-transform: uppercase;
}

.metric-value {
    font-family: 'Orbitron', sans-serif;
    font-size: 32px;
    font-weight: 700;
    margin-top: 8px;
}

.status-banner {
    padding: 18px 24px;
    border-radius: 12px;
    font-size: 15px;
    font-weight: 600;
    margin-bottom: 20px;
    display: flex;
    align-items: center;
    gap: 12px;
}

.status-safe {
    border: 1px solid rgba(34, 197, 94, 0.2);
    background: rgba(34, 197, 94, 0.06);
    color: #4ade80;
}

.status-warning {
    border: 1px solid rgba(245, 158, 11, 0.2);
    background: rgba(245, 158, 11, 0.06);
    color: #fbbf24;
}

.status-high {
    border: 1px solid rgba(249, 115, 22, 0.25);
    background: rgba(249, 115, 22, 0.07);
    color: #fb923c;
}

.status-danger {
    border: 1px solid rgba(239, 68, 68, 0.25);
    background: rgba(239, 68, 68, 0.07);
    color: #f87171;
}

.probability-bar-bg {
    width: 100%;
    height: 18px;
    background: rgba(255, 255, 255, 0.08);
    border-radius: 12px;
    overflow: hidden;
    margin-bottom: 14px;
}

.probability-bar-fill {
    height: 100%;
    width: 0;
    border-radius: 12px;
    transition: width 1.2s ease-in-out;
}

.signal-item {
    padding: 12px 16px;
    margin-bottom: 10px;
    border-radius: 10px;
    background: rgba(255, 255, 255, 0.015);
    border: 1px solid rgba(255, 255, 255, 0.04);
    font-size: 13.5px;
    color: #d1d5db;
}

.signal-item code {
    background: rgba(6, 182, 212, 0.1) !important;
    color: #22d3ee !important;
    border: 1px solid rgba(6, 182, 212, 0.2) !important;
    padding: 2px 6px !important;
    border-radius: 6px !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 13px !important;
}

.scan-step {
    padding: 12px 16px;
    border-radius: 10px;
    background: rgba(6, 182, 212, 0.04);
    border: 1px solid rgba(6, 182, 212, 0.15);
    color: #22d3ee;
    font-family: 'JetBrains Mono', monospace;
    font-size: 13px;
    margin-bottom: 8px;
}

div[data-testid="stTextInput"] input {
    background-color: #090d16 !important;
    color: #ffffff !important;
    border: 1px solid rgba(255, 255, 255, 0.08) !important;
    border-radius: 12px !important;
    padding: 14px 16px !important;
    font-size: 15px !important;
    font-family: 'JetBrains Mono', monospace;
}

.stButton>button {
    background: linear-gradient(90deg, #0284c7 0%, #06b6d4 100%) !important;
    color: #ffffff !important;
    font-weight: 600 !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 14px 24px !important;
    font-size: 15px !important;
    box-shadow: 0 4px 20px rgba(6, 182, 212, 0.2) !important;
}

.stButton>button:hover {
    transform: translateY(-1px);
    box-shadow: 0 6px 26px rgba(6, 182, 212, 0.35) !important;
}

div[data-testid="stProgress"] > div > div > div > div {
    background-color: #06b6d4 !important;
}
</style>
""", unsafe_allow_html=True)

# SIDEBAR
st.sidebar.markdown(
    '<div style="text-align:center; padding-top:20px;"><span style="font-size:44px; filter:drop-shadow(0 0 12px rgba(6,182,212,0.4));">🛡️</span></div>',
    unsafe_allow_html=True
)

st.sidebar.markdown(
    '<div style="font-family:Orbitron; font-size:16px; font-weight:700; color:white; text-align:center; letter-spacing:2px; margin-bottom:25px;">CYBERSCOPE SYSTEM</div>',
    unsafe_allow_html=True
)

st.sidebar.markdown("<hr style='border-color:rgba(255,255,255,0.05);'>", unsafe_allow_html=True)

model_choice = st.sidebar.selectbox(
    "Predictive Core Engine",
    ["XGBoost Neural-Ensemble", "Random Forest Classifier"]
)

# Fixed internal model mapping for cleaner demo experience
phishing_label = 0
legitimate_label = 1

st.sidebar.markdown("""
<div style="padding:14px; background:rgba(34,197,94,0.04); border:1px solid rgba(34,197,94,0.15); border-radius:10px; color:#4ade80; font-size:12.5px; line-height:1.5; margin-top:20px;">
    ⚡ <strong>PRODUCTION RUNTIME</strong><br>
    Hybrid ML + heuristic phishing analysis active.
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown("<br><br>", unsafe_allow_html=True)

if st.sidebar.button("🧼 Reset Telemetry Buffers", width="stretch"):
    st.session_state.scan_history = []
    st.rerun()

# HEADER
h1, h2 = st.columns([1, 15])

with h1:
    st.markdown(
        '<div style="font-size:42px; padding-top:4px; filter:drop-shadow(0 0 10px rgba(6,182,212,0.3));">🧠</div>',
        unsafe_allow_html=True
    )

with h2:
    st.markdown('<div class="cyber-title">AI-Powered Threat Intelligence Hub</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="cyber-subtitle">Real-time phishing risk analysis platform using ML heuristics and URL telemetry.</div>',
        unsafe_allow_html=True
    )

st.markdown("<div style='margin-top:8px;'></div>", unsafe_allow_html=True)

# INPUT
url = st.text_input(
    "Target Verification Node",
    key="url_input",
    value=st.session_state.get("url_input", ""),
    placeholder="Enter URL to analyze...",
    label_visibility="collapsed"
)

col_a, col_b = st.columns([1, 1])
with col_a:
    safe_clicked = st.button("Safe Example", use_container_width=True)
with col_b:
    phish_clicked = st.button("Phishing Example", use_container_width=True)

if safe_clicked:
    st.session_state.url_input = "https://www.google.com"
    url = st.session_state.url_input
elif phish_clicked:
    st.session_state.url_input = "http://verify-paypal-login.net"
    url = st.session_state.url_input
else:
    url = st.session_state.get("url_input", "")

analyze_triggered = st.button("⚡ Execute Live Vector Scan", width="stretch")

# ANALYSIS
if analyze_triggered:

    if not url.strip():
        st.toast("⚠️ Please enter a URL.", icon="❌")

    else:
        scan_box = st.empty()

        scan_steps = [
            "Analyzing live telemetry...",
            "Extracting URL features...",
            "Running heuristic evaluation...",
            "Checking SSL certificate authority...",
            "Checking typosquatting patterns...",
            "Capturing sandbox preview...",
            "Performing model inference...",
            "Finalizing threat appraisal..."
        ]

        for step in scan_steps:
            scan_box.markdown(f'<div class="scan-step">✓ {step}</div>', unsafe_allow_html=True)
            time.sleep(0.08)

        scan_box.empty()

        with st.spinner("Analyzing Threat Vectors..."):

            try:
                X = live_extract_features(url)
            except Exception as e:
                st.error(f"Feature extraction failed: {e}")
                X = pd.DataFrame()

            selected_model = xgb_model if "XGBoost" in model_choice else rf_model

            ml_phishing_probability = 0.0

            if selected_model is not None and not X.empty:
                try:
                    proba = selected_model.predict_proba(X)[0]
                    classes = list(selected_model.classes_)
                    phishing_index = classes.index(phishing_label)
                    ml_phishing_probability = proba[phishing_index]
                except Exception as e:
                    st.warning(f"⚠️ Model prediction calculation anomaly: {e}")

            parsed = urlparse(url)
            hostname = parsed.netloc.replace("www.", "")

            if hostname == "":
                hostname = url.replace("https://", "").replace("http://", "").split("/")[0]

            domain_name = hostname.split(".")[0]

            entropy_score = calculate_shannon_entropy(hostname)
            typo_detected, target_brand = check_typosquatting(domain_name)
            ssl_issuer = get_ssl_issuer(hostname)
            screenshot_path = capture_live_sandbox_screenshot(url)

            heuristic_risk_score = 0.0
            reasons = []

            is_ip = X.get("ip", pd.Series([0])).iloc[0] if not X.empty and "ip" in X.columns else 0
            nb_hyphens = X.get("nb_hyphens", pd.Series([0])).iloc[0] if not X.empty and "nb_hyphens" in X.columns else 0
            nb_at = X.get("nb_at", pd.Series([0])).iloc[0] if not X.empty and "nb_at" in X.columns else 0
            phish_hints = X.get("phish_hints", pd.Series([0])).iloc[0] if not X.empty and "phish_hints" in X.columns else 0
            shortening = X.get("shortening_service", pd.Series([0])).iloc[0] if not X.empty and "shortening_service" in X.columns else 0
            suspicious_tld = X.get("suspecious_tld", pd.Series([0])).iloc[0] if not X.empty and "suspecious_tld" in X.columns else 0
            dns_record = X.get("dns_record", pd.Series([1])).iloc[0] if not X.empty and "dns_record" in X.columns else 1
            whois_registered = X.get("whois_registered_domain", pd.Series([1])).iloc[0] if not X.empty and "whois_registered_domain" in X.columns else 1

            if is_ip == 1:
                reasons.append("IP address used instead of a verified hostname.")
                heuristic_risk_score += 40

            if nb_hyphens >= 2:
                reasons.append(f"Excessive hyphens detected ({nb_hyphens}), common in spoofed domains.")
                heuristic_risk_score += 25

            if nb_at > 0:
                reasons.append("@ symbol detected inside URL.")
                heuristic_risk_score += 35

            if phish_hints > 0:
                matched_words = [w for w in PHISH_HINTS if w in url.lower()]
                reasons.append(f"Suspicious phishing keywords detected: {', '.join(matched_words[:4])}.")
                heuristic_risk_score += phish_hints * 25

            if shortening == 1:
                reasons.append("Shortened URL service detected.")
                heuristic_risk_score += 40

            if suspicious_tld == 1:
                reasons.append("Suspicious top-level domain detected.")
                heuristic_risk_score += 25

            if entropy_score > 4:
                reasons.append(f"High entropy score ({entropy_score}) indicates generated/random domain behavior.")
                heuristic_risk_score += 20

            if typo_detected:
                reasons.append(f"Typosquatting detected. Domain mimics: <code>{target_brand}</code>")
                heuristic_risk_score += 75

            brand_impersonated = False
            for brand in ["google", "paypal", "microsoft", "netflix", "facebook", "apple", "amazon", "linkedin", "openai"]:
                if brand in domain_name.lower() and domain_name.lower() != brand:
                    brand_impersonated = True
                    reasons.append(f"Brand impersonation detected: <code>{brand.upper()}</code>")
                    heuristic_risk_score += 45
                    break

            if ssl_issuer == "Unknown / No Active SSL":
                reasons.append("SSL certificate missing or not verified.")
                heuristic_risk_score += 30

            if dns_record == 0:
                reasons.append("DNS record lookup failed. Domain may be inactive or fake.")
                heuristic_risk_score += 60

            if whois_registered == 0:
                reasons.append("WHOIS registration not found.")
                heuristic_risk_score += 50

            normalized_heuristic_score = min(heuristic_risk_score, 100)

            if dns_record == 0 or whois_registered == 0:
                risk_score = min(max(heuristic_risk_score, 15), 98)
            else:
                risk_score = (ml_phishing_probability * 100 * 0.65) + (normalized_heuristic_score * 0.35)

            ext = tldextract.extract(url)
            full_domain = f"{ext.domain}.{ext.suffix}".lower()

            trusted_domains = [
                "google.com", "github.com", "openai.com", "microsoft.com",
                "apple.com", "amazon.com", "linkedin.com", "paypal.com",
                "netflix.com", "facebook.com"
            ]

            if full_domain in trusted_domains and ssl_issuer != "Unknown / No Active SSL" and not brand_impersonated:
                risk_score = min(max((len(url) / 10.0) + (entropy_score * 1.5), 5.0), 20.0)

            risk_score = min(max(risk_score, 1), 99)

            probability = risk_score / 100
            is_phishing = risk_score >= 50

            if not reasons:
                reasons.append("Structural and threat intelligence signals fall within safe baseline parameters.")

            summary_points = []
            if phish_hints > 0:
                summary_points.append("Suspicious keyword detected")
            if nb_hyphens >= 2:
                summary_points.append("Excessive hyphens detected")
            if typo_detected or brand_impersonated:
                summary_points.append("Brand impersonation pattern identified")
            if parsed.scheme == "http":
                summary_points.append("HTTP protocol used instead of HTTPS")

            flag_count = 0 if "safe baseline" in reasons[0] else len(reasons)

        if risk_score >= 76:
            threat_level = "CRITICAL"
            threat_color = "#ef4444"
            risk_level, alert_class, alert_icon = "Critical", "status-danger", "🚨"
        elif risk_score >= 51:
            threat_level = "HIGH"
            threat_color = "#f97316"
            risk_level, alert_class, alert_icon = "High", "status-high", "🔥"
        elif risk_score >= 21:
            threat_level = "MEDIUM"
            threat_color = "#fbbf24"
            risk_level, alert_class, alert_icon = "Medium", "status-warning", "⚠️"
        else:
            threat_level = "SAFE"
            threat_color = "#4ade80"
            risk_level, alert_class, alert_icon = "Safe", "status-safe", "🟢"

        bar_gradient = "#4ade80" if threat_level == "SAFE" else "#fbbf24" if threat_level == "MEDIUM" else "#f97316" if threat_level == "HIGH" else "#ef4444"

        if is_phishing:
            sandbox_status = "ISOLATED"
            sandbox_color = "#f87171"
            sandbox_label = "Sandbox Node"
        elif screenshot_path:
            sandbox_status = "SAFE"
            sandbox_color = "#4ade80"
            sandbox_label = "Sandbox Status"
        else:
            sandbox_status = "MONITOR"
            sandbox_color = "#fbbf24"
            sandbox_label = "Sandbox Status"

        result_label = "Phishing Matrix Match" if is_phishing else "Legitimate Signature Verified"

        scan_record = {
            "Time": datetime.now().strftime("%H:%M:%S"),
            "URL": url,
            "Engine": model_choice.split()[0],
            "Prediction": result_label,
            "Probability": f"{risk_score:.2f}%",
            "Risk Status": risk_level,
            "Entropy": entropy_score,
            "SSL Issuer": ssl_issuer,
            "Screenshot": "Captured" if screenshot_path else "Failed",
            "Flags": flag_count
        }

        st.session_state.scan_history.insert(0, scan_record)

        st.markdown(f"### 📡 Telemetry Analytics Console: `{hostname}`")

        st.markdown(
            f'<div class="status-banner {alert_class}"><span>{alert_icon}</span><span>{result_label.upper()} — SYSTEM APPRAISAL: {risk_level.upper()}</span></div>',
            unsafe_allow_html=True
        )

        col1, col2, col3, col4, col5 = st.columns(5)

        with col1:
            st.markdown(
                f'<div class="cyber-card metric-container"><div class="metric-label">Phishing Score</div><div class="metric-value" style="color:{"#f87171" if is_phishing else "#4ade80"};">{risk_score:.2f}%</div></div>',
                unsafe_allow_html=True
            )

        with col2:
            st.markdown(
                f'<div class="cyber-card metric-container"><div class="metric-label">Threat Level</div><div class="metric-value" style="font-size:24px; line-height:1.1; color:{threat_color};">{threat_level}</div></div>',
                unsafe_allow_html=True
            )

        with col3:
            st.markdown(
                f'<div class="cyber-card metric-container"><div class="metric-label">Threat Flags</div><div class="metric-value" style="color:#fbbf24;">{flag_count}</div></div>',
                unsafe_allow_html=True
            )

        with col4:
            st.markdown(
                f'<div class="cyber-card metric-container"><div class="metric-label">String Entropy</div><div class="metric-value" style="color:#a78bfa;">{entropy_score}</div></div>',
                unsafe_allow_html=True
            )

        with col5:
            st.markdown(
                f'<div class="cyber-card metric-container"><div class="metric-label">{sandbox_label}</div><div class="metric-value" style="font-size:22px; color:{sandbox_color};">{sandbox_status}</div></div>',
                unsafe_allow_html=True
            )

        # =========================
        # LOWER ANALYTICS SECTION
        # =========================

        left_col, right_col = st.columns([1.4, 1], gap="large")

        with left_col:

            st.markdown("""
            <h3 style='font-size:34px; margin-bottom:10px;'>
            🧠 AI Explainability & Reason Analysis
            </h3>
            """, unsafe_allow_html=True)

            if summary_points:
                for exp in summary_points:
                    st.markdown(
                        f"""
                        <div style="
                            padding:14px;
                            margin-bottom:10px;
                            border-radius:12px;
                            background:rgba(15,23,42,0.65);
                            border-left:3px solid #22c55e;
                            color:#e2e8f0;
                            font-size:14px;
                        ">
                        {exp}
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

        with right_col:

            st.markdown("""
            <h3 style='font-size:34px; margin-bottom:10px;'>
            📊 Threat Probability Spectrum
            </h3>
            """, unsafe_allow_html=True)

            st.progress(float(probability))

            st.markdown(
                f"""
                <div style='margin-top:10px; color:#22c55e; font-weight:600;'>
                    Threat Probability: {round(probability * 100, 2)}%
                </div>
                """,
                unsafe_allow_html=True
            )


        # =========================
        # SANDBOX PREVIEW
        # =========================

        if screenshot_path:

            st.markdown("""
            <h3 style='font-size:36px; margin-bottom:15px;'>
            🖼️ Secure Sandbox Preview
            </h3>
            """, unsafe_allow_html=True)

            st.markdown("""
            <style>
            img {
                border-radius: 18px;
            }
            </style>
            """, unsafe_allow_html=True)

            center1, center2, center3 = st.columns([1, 3, 1])

            with center2:
                st.image(screenshot_path, width=600)

        else:
            st.markdown(
                """
                <div style="padding:20px; text-align:center; border:1px dashed rgba(239,68,68,0.2);
                border-radius:12px; background:rgba(239,68,68,0.02); color:#f87171;
                font-size:13.5px; margin-bottom:25px;">
                    ⚠️ Sandbox preview unavailable. Target may be inactive, blocked, or isolated.
                </div>
                """,
                unsafe_allow_html=True
            )


        # ===== FEATURE TABLE ONLY INSIDE EXPANDER =====
        with st.expander("🛠️ Comprehensive 87-Feature System Tensors"):
            if not X.empty:
                st.dataframe(X, width="stretch")
            else:
                st.info("No feature vector was extracted.")

st.markdown("<br>", unsafe_allow_html=True)
st.markdown("### 📜 Recent Scan History")

if not st.session_state.scan_history:
    st.markdown(
        '<div class="cyber-card" style="text-align:center; padding:20px 20px; min-height:120px; display:flex; align-items:center; justify-content:center;"><span style="font-size:24px; color:#4b5563; margin-right:10px;">📟</span><p style="color:#6b7280; font-family:JetBrains Mono; font-size:13px; margin:0;">Recent scan history is empty — try a sample URL.</p></div>',
        unsafe_allow_html=True
    )
else:
    history_df = pd.DataFrame(st.session_state.scan_history)

    st.dataframe(
        history_df.style.map(
            lambda v: "color:#f87171; font-weight:600;" if "Phishing" in str(v)
            else ("color:#4ade80; font-weight:600;" if "Legitimate" in str(v) else ""),
            subset=["Prediction"]
        ),
        width="stretch"
    )

    csv_data = history_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="📥 Export Session Threat Logs (CSV Format)",
        data=csv_data,
        file_name=f"cyber_threat_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
        mime="text/csv",
        width="stretch"
    )

st.markdown("<br><hr style='border-color:rgba(255,255,255,0.03);'>", unsafe_allow_html=True)
st.markdown(
    "<p style='text-align:center; color:#4b5563; font-size:11px; font-family:JetBrains Mono; letter-spacing:1px;'>AI CYBERSCOPE SYSTEM • ENTERPRISE PRODUCTION SUITE • BUILD V4.2</p>",
    unsafe_allow_html=True
)