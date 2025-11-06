import os
import json
from typing import List, TypedDict, Literal

from dotenv import load_dotenv

# RAG
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings

# LLM providers
from openai import OpenAI
import google.generativeai as genai

# LangGraph
from langgraph.graph import StateGraph, END

load_dotenv()

DATA_DIR = os.getenv("DATA_DIR", "data")
CHROMA_DIR = os.getenv("CHROMA_DIR", "chroma_db")
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

Provider = Literal["openai", "gemini"]

# ---------- Vector store ----------
def build_or_load_vectorstore(data_dir: str = DATA_DIR, persist_dir: str = CHROMA_DIR):
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(persist_dir, exist_ok=True)
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)

    if os.path.isdir(persist_dir) and os.listdir(persist_dir):
        print(f"[retrieve] Using existing Chroma at {persist_dir}")
        return Chroma(collection_name="rag_collection", embedding_function=embeddings, persist_directory=persist_dir)

    print(f"[retrieve] Building Chroma from data in {data_dir} → {persist_dir}")
    loader = DirectoryLoader(data_dir, glob="**/*.txt", loader_cls=TextLoader, show_progress=True)
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=120)
    chunks = splitter.split_documents(docs)
    vs = Chroma.from_documents(chunks, embeddings, collection_name="rag_collection", persist_directory=persist_dir)
    vs.persist()
    print(f"[retrieve] Indexed {len(chunks)} chunks.")
    return vs

# ---------- State ----------
class AgentState(TypedDict, total=False):
    question: str
    plan: str
    docs: List[str]
    answer: str
    reflection: str
    relevant: bool
    provider: Provider
    model: str

# ---------- Nodes ----------
def plan_node(state: AgentState) -> AgentState:
    q = state["question"].strip()
    print(f"[plan] Question: {q}")
    plan_text = "Plan: Use retrieval for grounding, answer concisely, then reflect for relevance."
    print(f"[plan] {plan_text}")
    state["plan"] = plan_text
    return state

def retrieve_node(state: AgentState) -> AgentState:
    q = state["question"]
    vs = build_or_load_vectorstore()
    retriever = vs.as_retriever(search_kwargs={"k": 4})
    results = retriever.invoke(q)
    ctxs = [d.page_content for d in results]
    print("[retrieve] Top contexts:")
    for i, c in enumerate(ctxs, 1):
        preview = c.replace("\n", " ")[:180]
        print(f"  {i}. {preview}...")
    state["docs"] = ctxs
    return state

def _call_openai(messages, model: str):
    client = OpenAI()
    resp = client.chat.completions.create(model=model, messages=messages, temperature=0.2)
    return resp.choices[0].message.content.strip()

def _call_gemini(parts, model: str):
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY not set (required for Gemini).")
    genai.configure(api_key=api_key)
    mdl = genai.GenerativeModel(model)
    resp = mdl.generate_content(parts)
    return (resp.text or "").strip()

def answer_node(state: AgentState) -> AgentState:
    q = state["question"]
    docs = state.get("docs", [])
    provider = (state.get("provider") or os.getenv("DEFAULT_PROVIDER", "gemini")).lower()
    model = state.get("model") or (os.getenv("OPENAI_MODEL", "gpt-4o-mini") if provider=="openai" else os.getenv("GEMINI_MODEL", "gemini-1.5-flash"))

    context = "\n\n".join([f"[Doc {i+1}] {c}" for i, c in enumerate(docs)]) or "No context."
    system = (
        "You are a helpful fitness education assistant. Use ONLY the provided context. "
        "If context is insufficient, say so briefly. Include a one-line safety disclaimer: "
        "'General wellness information, not medical advice.'"
    )
    user = f"Question: {q}\n\nContext:\n{context}\n\nAnswer in 3–6 concise sentences."

    print(f"[answer] Provider={provider} Model={model}")
    if provider == "openai":
        text = _call_openai(
            messages=[{"role":"system","content":system},{"role":"user","content":user}], model=model
        )
    else:
        text = _call_gemini([system, user], model=model)
    print(f"[answer] {text}")
    state["answer"] = text
    return state

def reflect_node(state: AgentState) -> AgentState:
    q = state["question"]
    ans = state.get("answer", "")
    provider = (state.get("provider") or os.getenv("DEFAULT_PROVIDER", "gemini")).lower()
    model = state.get("model") or (os.getenv("OPENAI_MODEL", "gpt-4o-mini") if provider=="openai" else os.getenv("GEMINI_MODEL", "gemini-1.5-flash"))

    judge_inst = (
        "Return a compact JSON with keys: relevant (true/false), reason (string <= 120 chars). "
        "Judge if the answer addresses the user question and appears grounded in the provided context."
    )
    prompt = f"{judge_inst}\nQuestion: {q}\nAnswer: {ans}"

    print("[reflect] LLM-as-judge...")
    if provider == "openai":
        raw = _call_openai(
            messages=[{"role":"system","content":"Return a short JSON only."},
                      {"role":"user","content":prompt}], model=model
        )
    else:
        raw = _call_gemini(prompt, model=model)

    try:
        parsed = json.loads(raw)
    except Exception:
        parsed = {"relevant": ("true" in raw.lower() or "yes" in raw.lower()), "reason": raw[:120]}
    print(f"[reflect] {parsed}")
    state["reflection"] = parsed.get("reason", "n/a")
    state["relevant"] = bool(parsed.get("relevant", False))
    return state

# ---------- Graph ----------
def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("plan_step", plan_node)
    graph.add_node("retrieve_step", retrieve_node)
    graph.add_node("answer_step", answer_node)
    graph.add_node("reflect_step", reflect_node)
    graph.set_entry_point("plan_step")
    graph.add_edge("plan_step", "retrieve_step")
    graph.add_edge("retrieve_step", "answer_step")
    graph.add_edge("answer_step", "reflect_step")
    graph.add_edge("reflect_step", END)
    return graph.compile()

def run_once(question: str, provider: Provider = "gemini", model: str | None = None):
    app = build_graph()
    final_state = app.invoke({"question": question, "provider": provider, "model": model})
    print("\n=== FINAL OUTPUT ===")
    print(f"Answer: {final_state.get('answer')}")
    print(f"Relevant: {final_state.get('relevant')} | Reason: {final_state.get('reflection')}")
    return final_state

if __name__ == "__main__":
    print("RAG Q&A Agent — interactive mode")
    print("Type your question and press Enter. Type 'exit' to quit.")
    default_provider = os.getenv("DEFAULT_PROVIDER", "gemini").lower()
    while True:
        try:
            q = input("\nYou: ").strip()
            if not q:
                continue
            if q.lower() in {"exit", "quit", "q"}:
                print("Goodbye!")
                break
            state = run_once(q, provider=default_provider)
            print("\nAssistant:")
            print(state.get("answer", ""))
            print("\nJudge:")
            print(f"  relevant: {state.get('relevant')}")
            print(f"  reason  : {state.get('reflection')}")
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break
