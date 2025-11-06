import os
import io
import time
import shutil
import streamlit as st
from dotenv import load_dotenv
from rag_agent_toggle import run_once, build_or_load_vectorstore

load_dotenv()

st.set_page_config(page_title="RAG Q&A Agent", page_icon="🏋️", layout="centered")

# ---- Header image ----
ASSETS_DIR = "assets"
os.makedirs(ASSETS_DIR, exist_ok=True)
local_img = os.path.join(ASSETS_DIR, "fitness.jpg")
fallback_url = "https://images.unsplash.com/photo-1517836357463-d25dfeac3438?q=80&w=1200&auto=format&fit=crop"
st.image(local_img if os.path.exists(local_img) else fallback_url, use_container_width=True, caption="Fitness & Wellness")

st.title("RAG Q&A Agent")
st.caption("LangGraph + Chroma + (Gemini | OpenAI) → Plan • Retrieve • Answer • Reflect")
st.info("General wellness information, not medical advice.", icon="ℹ️")

# ---- Sidebar ----
with st.sidebar:
    st.header("Settings")
    provider = st.selectbox("Provider", ["gemini", "openai"], index=0)
    default_model = "gemini-2.5-flash" if provider == "gemini" else "gpt-4o-mini"
    model = st.text_input("Model", value=default_model)

    st.markdown("---")
    st.subheader("Add Knowledge (optional)")
    st.caption("Upload small .txt files to extend retrieval context.")
    uploads = st.file_uploader("Upload .txt files", type=["txt"], accept_multiple_files=True)
    if uploads:
        data_dir = os.getenv("DATA_DIR", "data")
        os.makedirs(data_dir, exist_ok=True)
        for f in uploads:
            # write uploaded txt to data/
            with open(os.path.join(data_dir, f.name), "wb") as out:
                out.write(f.read())
        # rebuild vector store so new docs are searchable next run
        build_or_load_vectorstore()
        st.success(f"Added {len(uploads)} file(s) to knowledge base.", icon="✅")

    st.markdown("---")
    if st.button("Clear chat", type="secondary"):
        st.session_state.history = []
        st.experimental_rerun()

# ---- Session state for chat ----
if "history" not in st.session_state:
    st.session_state.history = []   # [{role, text, meta}]

# ---- Chat display ----
if st.session_state.history:
    for turn in st.session_state.history:
        if turn["role"] == "user":
            with st.chat_message("user"):
                st.markdown(turn["text"])
        else:
            with st.chat_message("assistant"):
                st.markdown(turn["text"])
                meta = turn.get("meta", {})
                with st.expander("Reflection"):
                    st.write({"relevant": meta.get("relevant"), "reason": meta.get("reflection")})

# ---- Input (Enter-to-send) ----
user_msg = st.chat_input("Ask a fitness or nutrition question...")
if user_msg:
    st.session_state.history.append({"role": "user", "text": user_msg})
    with st.chat_message("user"):
        st.markdown(user_msg)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            t0 = time.time()
            result = run_once(user_msg, provider=provider, model=model)
            dt = time.time() - t0
        ans = result.get("answer", "")
        st.markdown(ans)
        meta = {"relevant": result.get("relevant"), "reflection": result.get("reflection"), "latency_s": round(dt, 2)}
        st.session_state.history.append({"role": "assistant", "text": ans, "meta": meta})
