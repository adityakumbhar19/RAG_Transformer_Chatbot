"""CLI usage: python rag.py "your question" """
import sys
import threading
import config
from store import get_collection, embed_query

_tokenizer = None
_model = None


def get_llm():
    """Loads the Hugging Face model once and reuses it (slow the first time)."""
    global _tokenizer, _model
    if _model is None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        print(f"Loading {config.LLM_MODEL} (first time only, may take a minute)...")
        _tokenizer = AutoTokenizer.from_pretrained(config.LLM_MODEL)
        if _tokenizer.pad_token_id is None:
            _tokenizer.pad_token = _tokenizer.eos_token
        _model = AutoModelForCausalLM.from_pretrained(
            config.LLM_MODEL,
            dtype=torch.float32,   # CPU-friendly (was torch_dtype, now deprecated)
            device_map="cpu",
        )
    return _tokenizer, _model


PROMPT = """Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't know based on the documents."
Cite sources like (file.pdf, p.3) after each claim.

Context:
{context}

Question: {question}"""


def retrieve(question: str, k: int = config.TOP_K) -> list[dict]:
    res = get_collection().query(query_embeddings=[embed_query(question)], n_results=k)
    return [
        {"text": d, "source": m["source"], "page": m["page"], "distance": dist}
        for d, m, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
    ]


def build_prompt(question: str, hits: list[dict]) -> str:
    context = "\n\n".join(f"[{h['source']} p.{h['page']}]\n{h['text']}" for h in hits)
    return PROMPT.format(context=context, question=question)


def stream_answer(question: str, hits: list[dict]):
    """Yields text pieces as the local Hugging Face model generates them."""
    import torch
    from transformers import TextIteratorStreamer

    tokenizer, model = get_llm()
    messages = [{"role": "user", "content": build_prompt(question, hits)}]
    # return_dict=True gives a dict with input_ids/attention_mask, which is
    # the reliable way to call apply_chat_template across transformers versions.
    encoded = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
    )
    input_ids = encoded["input_ids"]
    attention_mask = encoded.get("attention_mask")

    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    gen_kwargs = dict(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=config.MAX_NEW_TOKENS,
        temperature=config.TEMPERATURE,
        do_sample=config.TEMPERATURE > 0,
        pad_token_id=tokenizer.pad_token_id,
        streamer=streamer,
    )
    thread = threading.Thread(target=model.generate, kwargs=gen_kwargs)
    thread.start()
    for piece in streamer:
        yield piece
    thread.join()


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or input("Question: ")
    hits = retrieve(q)
    if not hits:
        sys.exit("No documents ingested yet. Run: python ingest.py")
    print()
    for piece in stream_answer(q, hits):
        print(piece, end="", flush=True)
    print("\n\nSources:")
    for h in hits:
        print(f"  - {h['source']} p.{h['page']}")