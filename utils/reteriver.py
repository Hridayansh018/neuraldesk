from .vectorstore import load_chunks, load_index
from .embeddings import embed_query

def retrieve_chunks(q:str, k : int = 5):
    chunks = load_chunks()
    index = load_index()
    q_vector = embed_query(q)
    scores, indices = index.search(q_vector, k)
    results = []
    for idx in indices[0]:
        if idx == -1:
            continue
        results.append(chunks[idx])
    return results