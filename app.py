"""Streamlit Web Application for Multi-Model Content-Based Movie Recommendation."""

import pandas as pd
import streamlit as st

from src.config import BENCHMARK_SUMMARY_PATH, MODEL_REGISTRY
from src.recommender import load_all_matrices, load_movies_catalog, recommend_by_model
from src.ui_components import inject_custom_css, render_movie_card, render_query_movie_banner


@st.cache_data(show_spinner="Đang nạp danh mục phim...")
def get_cached_catalog() -> pd.DataFrame:
    # Nạp và lưu đệm danh mục phim movies_master.csv vào bộ nhớ.
    return load_movies_catalog()


@st.cache_resource(show_spinner="Đang nạp ma trận vector của 4 mô hình...")
def get_cached_matrices() -> dict:
    # Nạp và lưu đệm toàn bộ ma trận nhúng của 4 mô hình vào RAM.
    return load_all_matrices()


def render_sidebar(df: pd.DataFrame, available_models: list[str]) -> tuple[int, str, int]:
    # Hiển thị thanh điều khiển bên trái để tìm phim, chọn mô hình và số lượng gợi ý.
    with st.sidebar:
        st.header("🎛️ Điều khiển hệ thống")
        keyword = st.text_input("Tìm kiếm theo tên phim", placeholder="Ví dụ: Jumanji, Toy Story...")
        filtered_df = df[df["display_label"].str.contains(keyword, case=False, na=False)] if keyword.strip() else df

        if filtered_df.empty:
            st.warning("Không tìm thấy phim phù hợp, đang hiển thị toàn bộ danh mục.")
            filtered_df = df

        selected_idx = st.selectbox(
            f"Chọn phim ({len(filtered_df):,} phim)",
            options=filtered_df.index.tolist(),
            format_func=lambda idx: df.loc[idx, "display_label"],
        )

        selected_model = st.selectbox(
            "Mô hình biểu diễn văn bản",
            options=available_models,
            format_func=lambda m: MODEL_REGISTRY[m]["label"],
        )
        top_n = st.slider("Số phim gợi ý (Top N)", min_value=3, max_value=10, value=5)
        st.info(MODEL_REGISTRY[selected_model]["description"])

    return int(selected_idx), selected_model, int(top_n)


def main() -> None:
    # Khởi chạy giao diện chính của ứng dụng gợi ý phim dựa trên nội dung.
    st.set_page_config(
        page_title="MovieLens Content-Based Recommender",
        page_icon="🎬",
        layout="wide",
    )
    inject_custom_css()

    st.title("🎬 Hệ thống Gợi ý Phim Dựa trên Nội dung (4 Thế hệ NLP)")
    st.caption("Đối chiếu TF-IDF, Doc2Vec, Bi-LSTM và LLM Embedding trên tập dữ liệu MovieLens.")

    df = get_cached_catalog()
    matrices = get_cached_matrices()
    available_models = list(matrices.keys())

    if not available_models:
        st.error("Chưa tìm thấy ma trận vector nào trong thư mục `embeddings/`.")
        st.stop()

    selected_idx, selected_model, top_n = render_sidebar(df, available_models)
    render_query_movie_banner(df.iloc[selected_idx])

    recs_df, latency_ms = recommend_by_model(
        movie_index=selected_idx,
        df=df,
        matrices=matrices,
        model_name=selected_model,
        top_n=top_n,
    )
    st.subheader(f"Top {top_n} gợi ý từ {MODEL_REGISTRY[selected_model]['label']}")
    st.caption(f"Thời gian truy vấn: **{latency_ms:.3f} ms** | Khớp thể loại: **{int(recs_df['is_genre_match'].sum())}/{top_n} phim**")
    for _, row in recs_df.iterrows():
        render_movie_card(row, compact=False)


if __name__ == "__main__":
    main()
