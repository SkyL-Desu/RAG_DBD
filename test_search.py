import chromadb, ollama
from fastembed import TextEmbedding

model = TextEmbedding("intfloat/multilingual-e5-large")
col = chromadb.PersistentClient(path="./chroma_data").get_collection("dbd", embedding_function=None)

ru = "какой перк ускоряет после починки всех генераторов?"
en = ollama.chat(
    model="qwen3.5:9b", think=False,
    messages=[{"role": "user", "content":
        "Translate into English using Dead by Daylight terms. Reply with the translation only: " + ru}],
).message.content

for query in (ru, en):
    vec = list(model.embed([f"query: {query}"]))
    for where in (None, {"role": "survivor"}):
        ids = col.query(query_embeddings=vec, n_results=col.count(), where=where)["ids"][0]
        print(query, "| фильтр:", where, "| место Adrenaline:", ids.index("perk_Adrenaline") + 1)