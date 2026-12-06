import json
from pathlib import Path
import streamlit as st
from rag_engine import RAGEngine, MODEL_NAME

st.set_page_config(page_title="What Would Lee Kuan Yew Do?", page_icon="🏛️", layout="centered")
ROOT = Path(__file__).resolve().parent
st.title("What Would Lee Kuan Yew Do?")
st.caption("RAG-powered historical perspective chatbot")
st.info("Educational AI simulation, not Lee Kuan Yew himself. Responses are interpretations of a small historical summary corpus, not authentic quotations.")
mode = st.sidebar.radio("Mode", ["Recorded demo", "Live RAG chat"])
st.sidebar.caption("9 source summaries · MiniLM · FAISS · Top-K 2 · threshold 0.20")

@st.cache_resource
def load_engine():
    return RAGEngine()

def show_result(result):
    st.markdown(result["answer"])
    if not result["citation_validation"]["passed"]:
        st.warning("Citation validation failed. Treat this answer with caution.")
    st.caption(f"Recorded or measured latency: {result['latency_seconds']:.3f} s · API called: {result.get('api_called', True)}")
    with st.expander("Retrieved evidence and citation checks"):
        for doc in result["retrieved_documents"]:
            st.markdown(f"**{doc['doc_id']} — {doc['title']} ({doc['year']})**")
            st.caption(f"{doc['source_type']} · cosine similarity {doc['similarity_score']:.4f}")
            st.markdown(f"[Source reference]({doc['source_url']})")
            st.write(doc["text"])
        if not result["retrieved_documents"]:
            st.write("No passage passed the similarity threshold.")
        st.json(result["citation_validation"])
        st.caption("Citation ID validity is not a factual accuracy score.")

if mode == "Recorded demo":
    st.warning("Replay of actual notebook outputs (RAG v2, Top-K 3, threshold 0.20, Gemini 3 Flash Preview). No new generation or API call occurs in this mode.")
    examples = json.loads((ROOT / "outputs/improved_chatbot_results.json").read_text(encoding="utf-8"))
    choice = st.selectbox("Select a recorded question", range(len(examples)), format_func=lambda i: examples[i]["question"])
    show_result(examples[choice])
else:
    import os
    try:
        configured_key = st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        configured_key = ""
    key = st.sidebar.text_input("Gemini API key (optional if server configured)", type="password") or configured_key or os.getenv("GEMINI_API_KEY", "")
    model = st.sidebar.text_input("Gemini model ID", value=MODEL_NAME)
    st.caption("Each question is retrieved independently; chat history is displayed but not included in the model prompt. The English embedding model may retrieve non-English questions less reliably.")
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if st.sidebar.button("Clear chat"):
        st.session_state.messages = []
    for result in st.session_state.messages:
        with st.chat_message("user"):
            st.write(result["question"])
        with st.chat_message("assistant"):
            show_result(result)
    if question := st.chat_input("Ask about leadership, history, geopolitics…", max_chars=1500):
        with st.chat_message("user"):
            st.write(question)
        with st.chat_message("assistant"):
            try:
                with st.spinner("Retrieving evidence…"):
                    result = load_engine().ask(question, api_key=key, model=model.strip())
                st.session_state.messages.append(result)
                show_result(result)
            except Exception as error:
                # Avoid exposing credentials or provider request details in the UI.
                msg = str(error)
                if "429" in msg: st.error("API quota exceeded. Try another available model or use Recorded demo.")
                elif "503" in msg: st.error("Model temporarily unavailable. Use Recorded demo or select another model.")
                elif "404" in msg: st.error("Model unavailable for this account. Check the model ID.")
                elif isinstance(error, ValueError) and "API key" in msg: st.error("Enter a valid Gemini API key in the sidebar.")
                else: st.error("Live response could not be generated. Check API access, dependencies, and model availability.")
