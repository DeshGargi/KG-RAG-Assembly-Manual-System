"""Streamlit demo for the Multimodal Hybrid GraphRAG system (v2).

Run:  streamlit run app.py
The user enters their own Gemini API key; nothing is stored.
"""
import os
import sqlite3
import zipfile
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="Danfoss Manual Assistant", page_icon="🔧", layout="wide")
st.title("🔧 Danfoss Assembly Manual Assistant")
st.caption("Multimodal Hybrid GraphRAG over 3 Danfoss manuals: DCR Filter Drier, React RA click, EZ Clip to 5400 Series")

key = st.text_input("Enter your Gemini API key", type="password")
if not key:
    st.info("Enter your Gemini API key to start.")
    st.stop()


@st.cache_resource(show_spinner="Loading models and index (first run takes a few minutes)...")
def load_pipeline(api_key: str):
    os.environ["GEMINI_API_KEY"] = api_key
    import pipeline
    pipeline.GEMINI_API_KEY = api_key
    pipeline._genai_client = None
    # Restore the prebuilt Qdrant index if there is none yet
    if not (pipeline.QDRANT_DIR / "collection").exists():
        backup = pipeline.BASE_DIR / "artifacts" / "qdrant_backup.zip"
        if backup.exists():
            with zipfile.ZipFile(backup) as zf:
                for name in zf.namelist():
                    if "qdrant_db/" not in name or name.endswith("/"):
                        continue
                    rel = name.split("qdrant_db/", 1)[1]
                    out = pipeline.QDRANT_DIR / rel
                    out.parent.mkdir(parents=True, exist_ok=True)
                    out.write_bytes(zf.read(name))
        else:
            pipeline.index_all()
    return pipeline


pipeline = load_pipeline(key)

mode = st.radio(
    "Retrieval mode", ["hybrid", "baseline", "kg_only"], horizontal=True,
    help="hybrid = vector search + knowledge graph; baseline = vector only; kg_only = graph only",
)
question = st.text_input("Your question:")

if st.button("Submit") and question:
    with st.spinner("Thinking..."):
        try:
            r = pipeline.answer_query(question, mode=mode)
        except Exception as e:
            st.error(f"Error: {e}")
            st.stop()

    st.markdown("### Answer")
    st.write(r["answer"])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Query type", r["query_type"])
    c2.metric("Confidence", r["confidence"])
    c3.metric("Top score", f"{r['top_score']:.2f}")
    c4.metric("Latency", f"{r['latency_ms'] / 1000:.1f}s")

    if r["sources"]:
        with st.expander(f"Sources ({len(r['sources'])})"):
            for s in r["sources"]:
                st.markdown(f"**{s['chunk_id']}** · {s['manual']} · page {s['page']} · "
                            f"{s['content_type']} · score {s['rerank_score']:.2f}")
                p = s.get("image_path")
                if s["content_type"] == "image" and p and Path(p).exists():
                    st.image(p, width=400)
    if r["kg_triples"]:
        with st.expander(f"Knowledge graph facts ({len(r['kg_triples'])})"):
            for t in r["kg_triples"]:
                st.text(t)

if st.checkbox("Show query log"):
    try:
        import pandas as pd
        conn = sqlite3.connect(pipeline.SQLITE_PATH)
        df = pd.read_sql_query(
            "SELECT timestamp, query, query_type, confidence, top_score, latency_ms "
            "FROM query_logs ORDER BY id DESC LIMIT 50", conn)
        conn.close()
        st.dataframe(df) if len(df) else st.info("No queries logged yet.")
    except Exception as e:
        st.info(f"No log yet ({e})")
