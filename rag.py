"""RAG по Dead by Daylight: поиск в Chroma, реранкинг, ответ через Ollama."""
import re

import chromadb
import ollama
from fastembed import TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder

LLM = "qwen3.5:9b"
TOP_K = 5

# игровые статусы: по ним дополнительно ищем точное совпадение
TERMS = ["Endurance", "Haste", "Exhausted", "Exposed", "Hindered", "Blindness", "Oblivious"]

SYSTEM = """You are a Dead by Daylight assistant. Answer in English.
Use only facts from the context.
Three numbers separated by / are the values for the three perk tiers.
If a value is marked (unknown value), say that it is unknown.
Choose exactly one of two cases, never mix them.
Case 1, the context answers the question: answer in one or more full sentences,
only what was asked, then a new line "Sources: <names of the perks or characters used>".
Case 2, nothing in the context answers it: reply with this sentence and nothing else:
"The knowledge base has no answer to this question."
"""

embedder = TextEmbedding("intfloat/multilingual-e5-large")
reranker = TextCrossEncoder("jinaai/jina-reranker-v2-base-multilingual")
col = chromadb.PersistentClient(path="./chroma_data").get_collection("dbd", embedding_function=None)

everything = col.get()
BY_NAME = {m["name"].lower(): t for m, t in zip(everything["metadatas"], everything["documents"])}


def retrieve(question):
    # 1. документы, названия которых прямо упомянуты в вопросе
    q = question.lower()
    exact = [t for n, t in BY_NAME.items() if re.search(rf"(?<!\w){re.escape(n)}(?!\w)", q)]
    # 2. ищем по смыслу и по точному названию статуса
    terms = [t for t in TERMS if re.search(rf"\b{t.lower()}\b", q)]
    query = question
    vec = list(embedder.embed([f"query: {query}"]))
    found = col.query(query_embeddings=vec, n_results=50)["documents"][0]
    for term in terms:
        found += col.get(where_document={"$contains": term})["documents"]
    found = list(dict.fromkeys(found))
    # 3. реранкинг; вперёд идут документы, где есть и термин, и число из вопроса
    numbers = [n.replace(",", ".") for n in re.findall(r"\d+(?:[.,]\d+)?", q)]

    def matches(text):
        return bool(terms) and all(t in text for t in terms) and all(
            re.search(rf"(?<![\d.]){re.escape(n)}(?!\.?\d)", text) for n in numbers)

    scores = list(reranker.rerank(query, found))
    ranked = sorted(zip(scores, found), key=lambda x: (matches(x[1]), x[0]), reverse=True)
    return list(dict.fromkeys(exact + [t for _, t in ranked]))[:max(TOP_K, len(exact))]


def answer(question, docs=None):
    context = "\n\n".join(t[:2000] for t in docs or retrieve(question))
    return ollama.chat(
        model=LLM, think=False, stream=True,
        options={"num_ctx": 8192, "temperature": 0.1},
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ],
    )


if __name__ == "__main__":
    while question := input("\nQuestion (Enter to quit): ").strip():
        for part in answer(question):
            print(part.message.content, end="", flush=True)
        print()
