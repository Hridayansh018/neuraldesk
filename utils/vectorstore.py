import faiss
import pickle
import os

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

DOC_PATH = os.path.join(
    BASE_DIR,
    "context"
)

def create_index(vectors):
    if vectors.ndim != 2:
        raise ValueError(
            f"Expected 2D embeddings, got shape {vectors.shape}"
        )
    dimensions = vectors.shape[1]
    index = faiss.IndexFlatIP(dimensions)
    index.add(vectors)
    return index



def save_index(index, index_path=None):
    doc_vector_dir = f"{DOC_PATH}"
    os.makedirs(doc_vector_dir, exist_ok=True)
    full_index_path = f"{DOC_PATH}/index.faiss"
    faiss.write_index(index, full_index_path)

def load_index(index_path=None):
    full_index_path = f"{DOC_PATH}/index.faiss"
    return faiss.read_index(full_index_path)

def save_chunks(chunks, path=None):
    doc_dir = f"{DOC_PATH}"
    os.makedirs(doc_dir, exist_ok=True)
    full_chunks_path = f"{DOC_PATH}/chunks.pkl"
    with open(full_chunks_path, "wb") as f:
        pickle.dump(chunks, f)

def load_chunks(path=None):
    full_chunks_path = f"{DOC_PATH}/chunks.pkl"
    with open(full_chunks_path, "rb") as f:
        return pickle.load(f)