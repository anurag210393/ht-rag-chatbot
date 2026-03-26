# HR Policy Chatbot (RAG)

## Overview
RAG-based chatbot for HR policy Q&A using open-source stack:
- FAISS (vector store)
- SentenceTransformers (embeddings)
- LangChain
- FastAPI

## Setup
```bash
pip install -r requirements.txt
python ingest.py
uvicorn app.main:app --reload
```

## API
POST /chat
{
  "question": "What is leave policy?"
}
