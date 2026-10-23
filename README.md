# PDF RAG (free + local, Hugging Face)

Stack: PyMuPDF -> LangChain splitter -> bge-small embeddings -> Chroma -> Hugging Face Transformers (Qwen2.5) -> Streamlit

## Setup
    python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
    pip install -r requirements.txt

No separate server to install or run. The LLM downloads automatically
the first time you ask a question (a few GB), then loads into memory.

## Run
    streamlit run app.py --server.port 8502

Or CLI:
    python ingest.py
    python rag.py "What is this document about?"

## Changing the model
Edit LLM_MODEL in config.py:
    - Qwen/Qwen2.5-0.5B-Instruct    (lowest RAM, weakest answers)
    - Qwen/Qwen2.5-1.5B-Instruct    (default)
    - microsoft/Phi-3-mini-4k-instruct  (better answers, needs more RAM)