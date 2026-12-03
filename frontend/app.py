
import streamlit as st
import pandas as pd
import json
from pypdf import PdfReader
from backend import analyze_contract

st.set_page_config(
    page_title="ContractAI",
    layout="wide",
    page_icon="⚖️"
)

st.markdown("""
<style>
.stApp {
    background-color: #F7F4FA;
    color: #21152E;
}
[data-testid="stHeader"] {
    background-color: #F7F4FA;
}
[data-testid="stSidebar"] {
    background-color: #21152E;
}
[data-testid="stSidebar"] * {
    color: white !important;
}
h1, h2, h3, p, label {
    color: #21152E;
}
[data-testid="stMetric"] {
    background-color: white;
    border: 1px solid #E4D5F5;
    border-radius: 15px;
    padding: 22px;
}
[data-testid="stMetricLabel"] * {
    color: #62536F !important;
}
[data-testid="stMetricValue"] {
    color: #8000CC !important;
}
.stButton > button {
    background-color: #8000CC;
    color: white;
    border: none;
    border-radius: 10px;
    padding: 12px 25px;
}
.stButton > button:hover {
    background-color: #6200A3;
    color: white;
}
.stProgress > div > div > div > div {
    background-color: #9333EA;
}
</style>
""", unsafe_allow_html=True)

if "result" not in st.session_state:
    st.session_state.result = None

with st.sidebar:
    st.title("ContractAI")
    st.caption("INTELLIGENT CONTRACT REVIEW")

    page = st.radio(
        "Navigation",
        ["Dashboard", "Analyze Contract", "Methodology"]
    )

    st.divider()
    st.write("Accenture × Break Through Tech")
    st.caption("AI Contract Review Challenge")


def display_results(result):

    score = result["risk_score"]
    level = result["risk_level"]
    predictions = result["predictions"]

    high_count = sum(
        item["Risk Level"] == "High"
        for item in predictions
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Overall Risk Score", f"{score:.2f} / 100")
    col2.metric("Detected Categories", result["total_categories"])
    col3.metric("High-Risk Categories", high_count)

    if level == "High":
        st.error("Overall Review Priority: High")
    elif level == "Medium":
        st.warning("Overall Review Priority: Medium")
    else:
        st.success("Overall Review Priority: Low")

    st.divider()

    st.subheader("Detected Contract Clauses")

    if predictions:
        df = pd.DataFrame(predictions)

        st.dataframe(
            df,
            width="stretch",
            hide_index=True
        )

        st.subheader("Clause Risk Distribution")

        counts = df["Risk Level"].value_counts()
        st.bar_chart(counts, color="#9333EA")

        st.subheader("High-Priority Clauses")

        high = df[df["Risk Level"] == "High"]

        if not high.empty:
            st.dataframe(
                high,
                width="stretch",
                hide_index=True
            )
        else:
            st.info("No high-risk categories detected.")
    else:
        st.info("No clause categories detected.")

    with st.expander("Detailed Risk Assessment"):
        details = {
            key: value
            for key, value in result.items()
            if key != "predictions"
        }
        st.json(details)

    st.download_button(
        "Download Analysis Report",
        data=json.dumps(result, indent=4, default=str),
        file_name="contract_analysis.json",
        mime="application/json"
    )

    st.caption(
        "Model predictions may contain errors. "
        "Risk scores are preliminary review indicators, "
        "not legal conclusions."
    )


if page == "Dashboard":

    st.caption("AI-POWERED CONTRACT INTELLIGENCE")
    st.title("Contract Review Dashboard")
    st.write("Understand your contracts with greater clarity.")

    if st.session_state.result is None:

        st.info(
            "Upload a contract in Analyze Contract "
            "to generate your personalized risk assessment."
        )

        col1, col2, col3 = st.columns(3)

        col1.metric("Clause Categories", "41")
        col2.metric("Validation Micro F1", "80.99%")
        col3.metric("Validation Macro F1", "63.17%")

        st.subheader("How ContractAI Works")

        a, b, c = st.columns(3)

        with a:
            st.markdown("### 01. Upload")
            st.write("Upload a PDF or text contract.")

        with b:
            st.markdown("### 02. Analyze")
            st.write("ModernBERT predicts contract clause categories.")

        with c:
            st.markdown("### 03. Review")
            st.write("Explore risk indicators and review priorities.")

    else:
        display_results(st.session_state.result)


elif page == "Analyze Contract":

    st.caption("DOCUMENT ANALYSIS")
    st.title("Analyze Your Contract")
    st.write("Upload a document or paste contract text below.")

    uploaded = st.file_uploader(
        "Upload contract",
        type=["pdf", "txt"]
    )

    contract_text = ""

    if uploaded is not None:
        try:
            if uploaded.name.lower().endswith(".pdf"):
                reader = PdfReader(uploaded)

                contract_text = "\n".join(
                    page.extract_text() or ""
                    for page in reader.pages
                )
            else:
                contract_text = uploaded.getvalue().decode(
                    "utf-8", errors="replace"
                )

            if contract_text.strip():
                st.success("Document loaded successfully.")
            else:
                st.warning("No readable text found in the document.")

        except Exception as error:
            st.error(f"Unable to read document: {error}")

    text = st.text_area(
        "Contract Text",
        value=contract_text,
        height=250,
        placeholder="Paste your contract here..."
    )

    if st.button("Analyze Contract", width="stretch"):

        if not text.strip():
            st.warning("Please upload or enter a contract.")

        else:
            st.session_state.result = None

            with st.spinner("ModernBERT is analyzing your contract..."):
                try:
                    result = analyze_contract(text)
                    st.session_state.result = result

                except Exception as error:
                    st.error(f"Analysis failed: {error}")

    if st.session_state.result is not None:
        st.divider()
        st.subheader("Analysis Results")
        display_results(st.session_state.result)


elif page == "Methodology":

    st.title("Our Methodology")

    st.subheader("ModernBERT Clause Classification")

    st.write(
        "A fine-tuned ModernBERT model identifies "
        "41 contract clause categories using the CUAD dataset."
    )

    col1, col2 = st.columns(2)

    col1.metric("Validation Micro F1", "80.99%")
    col2.metric("Validation Macro F1", "63.17%")

    st.subheader("Risk Assessment Framework")

    signals = {
        "Clause Severity": 35,
        "Potentially Missing Clauses": 25,
        "Restrictive Terms": 25,
        "Ambiguity": 15
    }

    for signal, weight in signals.items():
        st.write(f"{signal}: {weight}%")
        st.progress(weight / 100)

    st.subheader("Risk Classification")

    st.error("High: 70–100")
    st.warning("Medium: 40–69.99")
    st.success("Low: Below 40")

    st.caption(
        "Risk scoring weights and thresholds "
        "require further validation."
    )

st.divider()
st.caption(
    "ContractAI | Accenture × Break Through Tech | "
    "Research Prototype | Not Legal Advice"
)
