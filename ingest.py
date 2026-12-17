"""Считает эмбеддинги для documents.json и складывает их в Chroma."""
import json

import chromadb
from fastembed import TextEmbedding

docs = json.load(open("documents.json", encoding="utf-8"))
model = TextEmbedding("intfloat/multilingual-e5-large")

texts = [d["text"] for d in docs]
vectors = list(model.embed([f"passage: {t}" for t in texts], batch_size=16))

client = chromadb.PersistentClient(path="./chroma_data")
if "dbd" in [c.name for c in client.list_collections()]:
    client.delete_collection("dbd")  # чтобы повторный запуск пересобрал базу
collection = client.create_collection(
    name="dbd", embedding_function=None,
    configuration={"hnsw": {"space": "cosine"}},
)
collection.add(
    ids=[d["id"] for d in docs],
    embeddings=vectors,
    documents=texts,
    metadatas=[d["metadata"] for d in docs],
)
print("Документов в базе:", collection.count())

# проверка поиска
query = "какой перк ускоряет после починки всех генераторов?"
result = collection.query(query_embeddings=list(model.embed([f"query: {query}"])), n_results=5)
for meta, dist in zip(result["metadatas"][0], result["distances"][0]):
    print(f"{1 - dist:.3f}  {meta['name']} ({meta['owner']})")
