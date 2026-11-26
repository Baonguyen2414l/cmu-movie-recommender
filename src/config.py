"""Configuration and model registry for the 4-model MovieLens recommender."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
EMBEDDINGS_DIR = BASE_DIR / "embeddings"

MOVIES_MASTER_PATH = DATA_DIR / "movies_master.csv"
BENCHMARK_SUMMARY_PATH = DATA_DIR / "benchmark_all_4models.csv"

MODEL_REGISTRY = {
    "TF-IDF": {
        "label": "TF-IDF (Baseline)",
        "file": EMBEDDINGS_DIR / "tfidf_matrix.npz",
        "kind": "sparse",
        "dim": 10000,
        "description": "Thống kê tần suất từ vựng N-gram (1, 2), ma trận thưa chuẩn hóa L2.",
    },
    "Doc2Vec": {
        "label": "Doc2Vec (PV-DBOW/DM)",
        "file": EMBEDDINGS_DIR / "doc2vec_embeddings.npy",
        "kind": "dense",
        "dim": 256,
        "description": "Mạng nơ-ron nông học không giám sát cấp độ đoạn văn (Gensim).",
    },
    "Bi-LSTM": {
        "label": "Bi-LSTM (Deep Sequential)",
        "file": EMBEDDINGS_DIR / "bilstm_embeddings.npy",
        "kind": "dense",
        "dim": 256,
        "description": "Mạng hồi quy hai chiều PyTorch + GloVe 300d, trích xuất từ bài toán phụ đa nhãn thể loại.",
    },
    "LLM-MiniLM": {
        "label": "LLM Embedding (all-MiniLM-L6-v2)",
        "file": EMBEDDINGS_DIR / "llm_embeddings.npy",
        "kind": "dense",
        "dim": 384,
        "description": "Sentence Transformer tiền huấn luyện với cơ chế Self-Attention đa đầu.",
    },
}


def get_available_models() -> list[str]:
    # Trả về danh sách tên các mô hình đã có file ma trận vector trên đĩa.
    return [name for name, cfg in MODEL_REGISTRY.items() if cfg["file"].exists()]
