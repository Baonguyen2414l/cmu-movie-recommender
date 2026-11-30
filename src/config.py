"""Cấu hình đường dẫn và danh mục 4 thế hệ mô hình NLP (v2 - Grid Search)."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data_v2"
EMBEDDINGS_DIR = BASE_DIR / "embeddings_v2"
CHARTS_DIR = BASE_DIR / "charts_v2"

MOVIES_MASTER_PATH = DATA_DIR / "movies_clean_master.csv"
BENCHMARK_SUMMARY_PATH = DATA_DIR / "benchmark_test_4models.csv"
ABLATION_SUMMARY_PATH = DATA_DIR / "ablation_gridsearch_test.csv"
PER_GENRE_PATH = DATA_DIR / "per_genre_test.csv"
CASE_STUDIES_PATH = DATA_DIR / "case_studies_test.csv"

MODEL_REGISTRY_OPT = {
    "TF-IDF Opt": {
        "label": "TF-IDF Opt (Unigram + Enriched)",
        "file": EMBEDDINGS_DIR / "tfidf_opt.npz",
        "kind": "sparse",
        "dim": 13865,
        "description": (
            "TF-IDF tối ưu qua Grid Search trên enriched_clean: "
            "max_features=15000 (13.865 từ thực tế), ngram=(1,1), min_df=2, max_df=0.85, sublinear_tf=True."
        ),
    },
    "Doc2Vec Opt": {
        "label": "Doc2Vec Opt (PV-DBOW + Zero-Mean)",
        "file": EMBEDDINGS_DIR / "doc2vec_opt.npy",
        "kind": "dense",
        "dim": 256,
        "description": (
            "Gensim Doc2Vec tối ưu trên enriched_clean: dm=0 (PV-DBOW), dbow_words=1, "
            "vector_size=256, window=10, kèm trừ vector trung bình tập Train."
        ),
    },
    "Bi-LSTM Opt": {
        "label": "Bi-LSTM Opt (GloVe + Self-Attention)",
        "file": EMBEDDINGS_DIR / "bilstm_opt.npy",
        "kind": "dense",
        "dim": 256,
        "description": (
            "PyTorch Bi-LSTM + GloVe 300d tối ưu qua Grid Search: hidden_size=256, dropout=0.5, "
            "Self-Attention, tầng chiếu 256d LayerNorm, pos_weight^0.35 và EarlyStopping."
        ),
    },
    "LLM-BGE Opt": {
        "label": "LLM-BGE Opt (BAAI/bge-base-en-v1.5)",
        "file": EMBEDDINGS_DIR / "llm_bge_opt.npy",
        "kind": "dense",
        "dim": 768,
        "description": (
            "BAAI/bge-base-en-v1.5 (768d) kết hợp 3 góc nhìn theo Grid Search: "
            "0.50 Overview + 0.25 Metadata + 0.25 Clean Tags, kèm trừ vector trung bình."
        ),
    },
}

MODEL_REGISTRY_BASE = {
    "TF-IDF Base": {
        "label": "TF-IDF Base (Overview Clean)",
        "file": EMBEDDINGS_DIR / "tfidf_base.npz",
        "kind": "sparse",
        "dim": 10000,
        "description": "TF-IDF cơ sở trên overview_clean: max_features=10000, ngram_range=(1,2), chuẩn hóa L2.",
    },
    "Doc2Vec Base": {
        "label": "Doc2Vec Base (PV-DM Default)",
        "file": EMBEDDINGS_DIR / "doc2vec_base.npy",
        "kind": "dense",
        "dim": 256,
        "description": "Gensim Doc2Vec cơ sở trên overview_clean: dm=1 (PV-DM), vector_size=256, window=5.",
    },
    "Bi-LSTM Base": {
        "label": "Bi-LSTM Base (Mean Pooling)",
        "file": EMBEDDINGS_DIR / "bilstm_base.npy",
        "kind": "dense",
        "dim": 256,
        "description": "PyTorch Bi-LSTM cơ sở: hidden_size=128 (256d), Masked Mean Pooling, chưa có EarlyStopping.",
    },
    "LLM-BGE Base": {
        "label": "LLM-BGE Base (Overview-Only)",
        "file": EMBEDDINGS_DIR / "llm_bge_base.npy",
        "kind": "dense",
        "dim": 768,
        "description": "BAAI/bge-base-en-v1.5 cơ sở: chỉ mã hóa overview_raw, chưa gộp Metadata và Tags.",
    },
}

MODEL_ACCENTS = {
    "TF-IDF": "#64748B",
    "Doc2Vec": "#0284C7",
    "Bi-LSTM": "#4F46E5",
    "LLM-BGE": "#0F766E",
}

CHART_GALLERY = [
    ("Hình 1 — Chẩn đoán 6 vấn đề dữ liệu thô (MovieLens 10M + TMDb)", CHARTS_DIR / "fig01_raw_data_diagnostics.png"),
    ("Hình 2 — Phễu làm sạch & phân tầng đa nhãn (8,685 phim)", CHARTS_DIR / "fig02_after_cleaning_eda.png"),
    ("Hình 3 — Kết quả Grid Search & chống Overfit Bi-LSTM trên Validation", CHARTS_DIR / "fig03_gridsearch_validation.png"),
    ("Hình 4 — Benchmark 4 thế hệ NLP trên tập Test (1,312 phim)", CHARTS_DIR / "fig04_test_benchmark_4models.png"),
    ("Hình 5 — Hiệu năng thể loại hiếm vs. phổ biến & Case Studies", CHARTS_DIR / "fig05_per_genre_and_cases.png"),
]


def get_model_accent(model_name: str) -> str:
    # Trả về mã màu đại diện theo nhóm họ mô hình để phân biệt trực quan giữa 4 thế hệ NLP.
    for prefix, color in MODEL_ACCENTS.items():
        if model_name.startswith(prefix):
            return color
    return "#3B82F6"


def get_registry(mode: str = "opt") -> dict[str, dict]:
    # Trả về bảng đăng ký mô hình tương ứng với chế độ Grid Search Tối ưu (opt) hoặc Baseline (base).
    return MODEL_REGISTRY_BASE if mode == "base" else MODEL_REGISTRY_OPT


def get_available_models(mode: str = "opt") -> list[str]:
    # Trả về danh sách tên các mô hình đã có file ma trận vector trên đĩa theo chế độ chọn.
    registry = get_registry(mode)
    return [name for name, cfg in registry.items() if cfg["file"].exists()]
