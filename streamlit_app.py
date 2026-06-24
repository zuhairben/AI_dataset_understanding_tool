from __future__ import annotations

import os

import pandas as pd
import requests
import streamlit as st


API_URL = os.getenv("API_URL", "http://localhost:8000")


st.set_page_config(page_title="AI Dataset Understanding Tool", layout="wide")
st.title("AI Dataset Understanding Tool")


def api_get(path: str):
    response = requests.get(f"{API_URL}{path}", timeout=30)
    response.raise_for_status()
    return response.json()


def api_post(path: str, **kwargs):
    response = requests.post(f"{API_URL}{path}", timeout=90, **kwargs)
    response.raise_for_status()
    return response.json()


with st.sidebar:
    st.caption(f"Backend: {API_URL}")
    uploaded_file = st.file_uploader("Upload dataset", type=["csv", "xlsx", "xls", "parquet", "json", "jsonl"])
    if uploaded_file and st.button("Analyze Dataset", type="primary", use_container_width=True):
        with st.spinner("Profiling and indexing dataset knowledge..."):
            files = {"file": (uploaded_file.name, uploaded_file.getvalue())}
            try:
                st.session_state["dataset"] = api_post("/datasets", files=files)
                st.session_state["dataset_id"] = st.session_state["dataset"]["dataset_id"]
                st.success("Dataset indexed.")
            except requests.HTTPError as exc:
                detail = exc.response.json().get("detail", str(exc)) if exc.response is not None else str(exc)
                st.error(detail)

    try:
        datasets = api_get("/datasets")
    except Exception:
        datasets = []

    if datasets:
        options = {f"{item['filename']} ({item['rows']} x {item['columns']})": item["dataset_id"] for item in datasets}
        selected_label = st.selectbox("Loaded datasets", list(options.keys()))
        if selected_label:
            st.session_state["dataset_id"] = options[selected_label]
            if st.button("Load Summary", use_container_width=True):
                st.session_state["dataset"] = api_get(f"/datasets/{st.session_state['dataset_id']}")


dataset = st.session_state.get("dataset")
dataset_id = st.session_state.get("dataset_id")

if not dataset:
    st.info("Upload a CSV, Excel, Parquet, JSON, or JSONL file to create a metadata knowledge base.")
    st.stop()

profile = dataset.get("profile", {})
quality_issues = dataset.get("quality_issues", [])
insights = dataset.get("insights", [])
recommendations = dataset.get("recommendations", [])

summary_cols = st.columns(5)
summary_cols[0].metric("Rows", profile.get("rows", 0))
summary_cols[1].metric("Columns", profile.get("columns", 0))
summary_cols[2].metric("Duplicates", profile.get("duplicate_rows", 0))
summary_cols[3].metric("Memory MB", profile.get("memory_usage_mb", 0))
summary_cols[4].metric("Index", dataset.get("backend", "ready"))

tabs = st.tabs(["Schema", "Quality", "Insights", "Ask", "ML Plan", "Report"])

with tabs[0]:
    columns = profile.get("column_profiles", [])
    if columns:
        schema_df = pd.DataFrame(
            [
                {
                    "column": column["name"],
                    "dtype": column["dtype"],
                    "semantic_type": column["semantic_type"],
                    "missing_pct": column["missing_pct"],
                    "unique_pct": column["unique_pct"],
                    "description": column["description"],
                }
                for column in columns
            ]
        )
        st.dataframe(schema_df, use_container_width=True, hide_index=True)

with tabs[1]:
    if quality_issues:
        st.dataframe(pd.DataFrame(quality_issues), use_container_width=True, hide_index=True)
    else:
        st.success("No major quality issues detected.")

with tabs[2]:
    if insights:
        for insight in insights:
            st.markdown(f"**{insight['insight']}**")
            st.caption(f"Confidence: {insight['confidence']} | Evidence: {insight['evidence']}")
    else:
        st.info("No insights generated yet.")

    if recommendations:
        st.subheader("Recommendations")
        for recommendation in recommendations:
            st.markdown(f"**{recommendation['title']}**")
            st.write(recommendation["recommendation"])
            st.caption(f"{recommendation['reason']} Evidence: {recommendation['evidence']}")

with tabs[3]:
    question = st.text_input("Ask about the dataset", placeholder="Which columns have severe missing values?")
    example_cols = st.columns(4)
    examples = [
        "What is the target variable?",
        "Which columns should be removed?",
        "Is there class imbalance?",
        "What preprocessing is required?",
    ]
    for idx, example in enumerate(examples):
        if example_cols[idx].button(example, use_container_width=True):
            question = example

    if question and st.button("Ask", type="primary"):
        with st.spinner("Retrieving evidence and answering..."):
            result = api_post(f"/datasets/{dataset_id}/ask", json={"question": question})
        st.markdown(result["answer"])
        with st.expander("Evidence"):
            for evidence in result["evidence"]:
                st.markdown(f"**{evidence['document_id']}**")
                st.code(evidence["content"])

with tabs[4]:
    if st.button("Generate ML Preparation Plan", type="primary"):
        st.session_state["plan"] = api_get(f"/datasets/{dataset_id}/plan")
    plan = st.session_state.get("plan")
    if plan:
        for step in plan["steps"]:
            st.markdown(f"**{step['order']}. {step['action']}**")
            st.write(step["reason"])
            if step["columns"]:
                st.caption(", ".join(step["columns"]))

with tabs[5]:
    if st.button("Generate Markdown Report", type="primary"):
        st.session_state["report"] = api_get(f"/datasets/{dataset_id}/report")["markdown"]
    report = st.session_state.get("report")
    if report:
        st.download_button("Download Report", report, file_name="dataset_report.md", mime="text/markdown")
        st.markdown(report)
