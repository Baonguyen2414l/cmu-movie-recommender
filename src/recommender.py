"""Động cơ gợi ý phim dựa trên nội dung cho 4 thế hệ mô hình NLP (v2)."""

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import normalize

from src.config import MOVIES_MASTER_PATH, get_registry


def parse_genres(genres_str: Any) -> list[str]:
    # Tách chuỗi thể loại phân cách bởi dấu '|' thành danh sách sạch.
    if not isinstance(genres_str, str) or not genres_str.strip():
        return []
    return [g.strip() for g in genres_str.split("|") if g.strip() and g.strip() != "(no genres listed)"]


def load_movies_catalog(path: Path = MOVIES_MASTER_PATH) -> pd.DataFrame:
    # Đọc tệp movies_clean_master.csv (8.685 phim), xử lý giá trị thiếu và giữ nguyên index 0..N-1.
    df = pd.read_csv(path).reset_index(drop=True)
    df["title_raw"] = df["title_raw"].fillna("").astype(str)
    df["title_clean"] = df["title_clean"].fillna(df["title_raw"]).astype(str)
    df["genres"] = df["genres"].fillna("").astype(str)
    df["overview"] = df["overview"].fillna(df.get("overview_raw", "")).fillna("").astype(str)
    df["meta_text"] = df["meta_text"].fillna("").astype(str)
    df["clean_tags_text"] = df["clean_tags_text"].fillna("").astype(str)
    df["split"] = df["split"].fillna("").astype(str)
    df["release_year"] = pd.to_numeric(df["release_year"], errors="coerce").fillna(0).astype(int)
    df["genre_list"] = df["genres"].apply(parse_genres)
    df["display_label"] = df.apply(
        lambda r: f"{r['title_clean']} ({r['release_year']})" if r["release_year"] > 0 else r["title_raw"],
        axis=1,
    )
    return df


def find_default_movie_index(
    df: pd.DataFrame,
    preferred_titles: tuple[str, ...] = ("Jumanji (1995)", "Toy Story (1995)"),
) -> int:
    # Tìm chỉ số dòng của phim mặc định theo display_label hoặc title_raw để không phụ thuộc số dòng cứng.
    for title in preferred_titles:
        match = df.index[(df["display_label"] == title) | (df["title_raw"] == title)].tolist()
        if match:
            return int(match[0])
    return 0


def _l2_normalize_dense(matrix: np.ndarray) -> np.ndarray:
    # Chuẩn hóa L2 theo từng hàng cho ma trận đặc để phép nhân vô hướng bằng Cosine Similarity.
    mat = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return mat / norms


def load_model_matrix(model_name: str, mode: str = "opt") -> Any:
    # Nạp ma trận vector nhúng của một mô hình theo chế độ (opt/base) và đảm bảo chuẩn hóa L2.
    registry = get_registry(mode)
    cfg = registry[model_name]
    file_path = cfg["file"]
    if not file_path.exists():
        raise FileNotFoundError(f"Không tìm thấy ma trận của mô hình {model_name}: {file_path}")

    if cfg["kind"] == "sparse":
        mat = sparse.load_npz(file_path).tocsr()
        return normalize(mat, norm="l2", axis=1, copy=False)

    mat = np.load(file_path)
    return _l2_normalize_dense(mat)


def load_all_matrices(mode: str = "opt") -> dict[str, Any]:
    # Nạp toàn bộ các ma trận mô hình hiện có trên đĩa cho chế độ đã chọn (opt hoặc base).
    registry = get_registry(mode)
    matrices: dict[str, Any] = {}
    for model_name, cfg in registry.items():
        if cfg["file"].exists():
            matrices[model_name] = load_model_matrix(model_name, mode=mode)
    return matrices


def compute_genre_overlap(query_genres: list[str], candidate_genres: list[str]) -> tuple[list[str], float, bool, bool]:
    # Tính danh sách thể loại trùng, hệ số Jaccard, cờ khớp >= 1 thể loại và cờ Strict Match (Jaccard >= 0.5).
    q_set = set(query_genres)
    c_set = set(candidate_genres)
    matched = [g for g in candidate_genres if g in q_set]
    union_size = len(q_set | c_set)
    jaccard = len(q_set & c_set) / union_size if union_size > 0 else 0.0
    return matched, jaccard, len(matched) > 0, jaccard >= 0.5


def recommend_by_model(
    movie_index: int,
    df: pd.DataFrame,
    matrices: dict[str, Any],
    model_name: str = "TF-IDF Opt",
    top_n: int = 5,
) -> tuple[pd.DataFrame, float]:
    # Truy xuất Top N phim tương đồng nhất theo Cosine Similarity và đo thời gian phản hồi trực tuyến (ms).
    if model_name not in matrices:
        raise ValueError(f"Mô hình '{model_name}' chưa được nạp.")
    if not (0 <= movie_index < len(df)):
        raise IndexError(f"movie_index {movie_index} nằm ngoài phạm vi 0..{len(df) - 1}.")

    matrix = matrices[model_name]
    start_time = time.perf_counter()

    if sparse.issparse(matrix):
        query_vec = matrix[movie_index]
        scores = (matrix @ query_vec.T).toarray().ravel()
    else:
        query_vec = matrix[movie_index]
        scores = matrix @ query_vec

    scores[movie_index] = -np.inf
    k = min(top_n, len(df) - 1)
    top_indices = np.argpartition(scores, -k)[-k:]
    top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]

    latency_ms = (time.perf_counter() - start_time) * 1000.0

    query_genres = df.iloc[movie_index]["genre_list"]
    rows = []
    for rank, idx in enumerate(top_indices, start=1):
        row = df.iloc[idx]
        matched, jaccard, is_match, is_strict = compute_genre_overlap(query_genres, row["genre_list"])
        sim_score = float(np.clip(scores[idx], -1.0, 1.0))
        rows.append(
            {
                "rank": rank,
                "movie_index": int(idx),
                "movie_id": int(row["movie_id"]),
                "title": row["title_clean"],
                "title_raw": row["title_raw"],
                "release_year": int(row["release_year"]),
                "genres": row["genres"],
                "genre_list": row["genre_list"],
                "matched_genres": matched,
                "is_genre_match": is_match,
                "is_strict_match": is_strict,
                "jaccard": jaccard,
                "similarity": sim_score,
                "similarity_pct": sim_score * 100.0,
                "overview": row["overview"],
                "meta_text": row["meta_text"],
                "clean_tags_text": row["clean_tags_text"],
            }
        )

    return pd.DataFrame(rows), latency_ms


def recommend_all_models(
    movie_index: int,
    df: pd.DataFrame,
    matrices: dict[str, Any],
    top_n: int = 5,
) -> dict[str, tuple[pd.DataFrame, float]]:
    # Chạy gợi ý song song trên tất cả mô hình đã nạp để hiển thị đối chiếu 4 cột.
    results: dict[str, tuple[pd.DataFrame, float]] = {}
    for model_name in matrices:
        results[model_name] = recommend_by_model(
            movie_index=movie_index,
            df=df,
            matrices=matrices,
            model_name=model_name,
            top_n=top_n,
        )
    return results
