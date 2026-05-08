# 🤖 RAG Chatbot v3 — Chat with any PDF

🔴 **Live Demo:** [huggingface.co/spaces/danish811/rag-chatbot-v3](https://huggingface.co/spaces/danish811/rag-chatbot-v3)

Upload any PDF → Ask questions → Get answers with memory.

---

## What This Does

A fully deployed RAG (Retrieval-Augmented Generation) chatbot that lets anyone upload a PDF and have a conversation with it. Follow-up questions work because conversational memory is built in.

---

## How It Works

```
PDF uploaded
    ↓
Split into 500-character chunks (RecursiveCharacterTextSplitter)
    ↓
Chunks converted to 384-dim vectors (MiniLM)
    ↓
Vectors stored in FAISS database
    ↓
User asks question
    ↓
FAISS finds most relevant chunks
    ↓
Chunks + question + chat history → Groq Llama 3.1
    ↓
Answer displayed on screen
    ↓
Saved to chat history (memory)
```

---

## Tech Stack

| Tool | Purpose |
|------|---------|
| Streamlit | Turns Python into a webpage |
| LangChain | Connects all AI components |
| FAISS | Vector database for fast similarity search |
| MiniLM (all-MiniLM-L6-v2) | Converts text to 384-dim vectors |
| Groq Llama 3.1 | Free LLM for answer generation |
| HuggingFace Spaces | Cloud deployment |

---

## Features

- Upload any PDF (up to 200MB)
- Ask questions in plain English
- Follow-up questions work (conversational memory)
- Free to use (Groq free tier)
- Fully deployed — no setup needed

---

## Run Locally

```bash
git clone https://github.com/muhammeddanisht/rag-chatbot-v3
cd rag-chatbot-v3
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Create `.env` file:
```
GROQ_API_KEY=your_key_here
```

Run:
```bash
streamlit run app.py
```

---

## Previous Versions

- v1 — Basic RetrievalQA chain
- v2 — Added conversational memory + ArXiv PDF
- v3 — Full Streamlit UI + PDF uploader + deployed

---

Built by [Muhammed Danish T](https://www.linkedin.com/in/muhammeddanisht) | AI/ML Engineer
