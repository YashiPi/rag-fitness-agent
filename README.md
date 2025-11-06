# 🏋️‍♂️ RAG Fitness Q&A Agent — LangGraph + Chroma

This project implements a **Retrieval-Augmented Generation (RAG) AI Agent** for answering fitness and wellness-related questions.

- The agent uses **LangGraph** to structure the workflow into four modular steps:
  **plan → retrieve → answer → reflect**.
- A local **ChromaDB** vector store provides retrieval-based grounding from a curated knowledge base, and the model selection is fully dynamic — users can run answers using either **Gemini** or **OpenAI** LLMs through a simple dropdown UI.
- A clean **Streamlit** user interface makes the agent interactive, supports **chat history**, and features optional **document upload** to extend the knowledge base at runtime.
- A **reflection** step uses LLM-as-Judge evaluation to verify relevance and contextual grounding.
- We also include an **evaluate.py** script to compute simple metric scores and enable **LangSmith** tracing.

---

## Key Features

| Feature            | Description                                                 |
| ------------------ | ----------------------------------------------------------- |
| RAG Pipeline       | Plan → Retrieve → Answer → Reflect workflow using LangGraph |
| Vector Database    | Local ChromaDB with MiniLM embeddings                       |
| Grounded Answers   | Strict use of retrieved context + safety disclaimer         |
| Multi-LLM Support  | Toggle between Gemini (default) & OpenAI                    |
| Clean Streamlit UI | Interactive chat interface + file upload                    |
| Reflection         | Relevance validation via LLM judge returning JSON           |
| Optional Tracing   | LangSmith project observability                             |
| Evaluation Script  | `evaluate.py` provides quality scoring                      |

---

## Architecture Overview

**RAG Workflow**

```
User Question
   │
   ▼
plan_step → retrieve_step → answer_step → reflect_step → Final Output
```

- **plan_step** → determine retrieval needs
- **retrieve_step** → retrieve top-k document chunks
- **answer_step** → generate grounded answer with safety disclaimer
- **reflect_step** → judge relevance & grounding, return verdict

---

## Tech Stack

| Component           | Technology                     |
| ------------------- | ------------------------------ |
| LLMs                | Gemini / OpenAI                |
| Graph Orchestration | LangGraph                      |
| Retrieval DB        | Chroma                         |
| Embeddings          | MiniLM (langchain-huggingface) |
| UI                  | Streamlit                      |
| Evaluation          | Keyword match + LLM-Judge      |
| Tracing             | LangSmith                      |

---

## Local Setup

```bash
python -m venv .venv
# Windows:
.\.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt

cp .env.example .env
# Add:
# GOOGLE_API_KEY = ...
# OPENAI_API_KEY = ...
# DEFAULT_PROVIDER = gemini
```

Run the app:

```bash
streamlit run app_toggle.py
```

Try prompts like:

- “What should I eat after a workout?”
- “How do I detect overtraining?”

---

## Evaluation

Run quality tests:

```bash
python evaluate.py
```

Outputs:

- Returned answer
- Reflection judgment
- Keyword-based score
- LangSmith trace logs

---

## Deployment — Streamlit Cloud

- Deployed Link: https://rag-qna-agent-ds2ycfcagm3vclmopzrxkq.streamlit.app/

---

## Safety Note

This system only provides:

> General wellness information, not medical guidance.

If a user asks about symptoms or health emergencies → model redirects to clinical help.

---

## Project Files

```
app_simple.py            # Clean Streamlit UI (with chat)
rag_agent_toggle.py      # RAG agent + LangGraph pipeline
evaluate.py              # Performance evaluator + judge scoring
requirements.txt         # Controlled dependencies
data/                    # Fitness knowledge base
assets/ (optional)       # Image for UI
.env.example             # Template for local setup
```

---

## License

For academic and interview demonstration purposes only.
