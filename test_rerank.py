import chromadb, ollama
from fastembed import TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder

model = TextEmbedding("intfloat/multilingual-e5-large")
reranker = TextCrossEncoder("jinaai/jina-reranker-v2-base-multilingual")
col = chromadb.PersistentClient(path="./chroma_data").get_collection("dbd", embedding_function=None)

ru = "какой перк ускоряет после починки всех генераторов?"
en = ollama.chat(model="qwen3.5:9b", think=False, options={"temperature": 0}, messages=[
    {"role": "system", "content": "You are a translator. Translate the user's Russian text into English. "
     "NEVER answer the question and never add names. 'перк' = perk, 'починка генераторов' = repairing generators."},
    {"role": "user", "content": ru}]).message.content
print("Перевод:", en)

for query in (ru, en):
    vec = list(model.embed([f"query: {query}"]))
    res = col.query(query_embeddings=vec, n_results=50)
    ids, texts = res["ids"][0], res["documents"][0]
    scores = list(reranker.rerank(query, texts))
    ranked = [i for _, i in sorted(zip(scores, ids), reverse=True)]
    place = ranked.index("perk_Adrenaline") + 1 if "perk_Adrenaline" in ranked else "не в топ-50"
    print("место Adrenaline:", place, "| топ-5:", ranked[:5])