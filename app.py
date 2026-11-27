"""Streamlit Web Application for Multi-Model Content-Based Movie Recommendation."""

import pandas as pd
import streamlit as st

from src.config import BENCHMARK_SUMMARY_PATH, MODEL_REGISTRY
from src.recommender import (
    load_all_matrices,
    load_movies_catalog,
    recommend_all_models,
    recommend_by_model,
)
from src.ui_components import (
    inject_custom_css,
    render_benchmark_charts,
    render_movie_card,
    render_query_movie_banner,
)


@st.cache_data(show_spinner="Đang nạp danh mục phim...")
def get_cached_catalog() -> pd.DataFrame:
    # Nạp và lưu đệm danh mục phim movies_master.csv vào bộ nhớ.
    return load_movies_catalog()


@st.cache_resource(show_spinner="Đang nạp ma trận vector của 4 mô hình...")
def get_cached_matrices() -> dict:
    # Nạp và lưu đệm toàn bộ ma trận nhúng của 4 mô hình vào RAM.
    return load_all_matrices()


@st.cache_data(show_spinner="Đang nạp bảng tổng hợp thực nghiệm...")
def get_cached_benchmark() -> pd.DataFrame | None:
    # Nạp tệp benchmark_all_4models.csv phục vụ hiển thị Dashboard đối chiếu.
    if not BENCHMARK_SUMMARY_PATH.exists():
        return None
    return pd.read_csv(BENCHMARK_SUMMARY_PATH)


def render_sidebar(df: pd.DataFrame, available_models: list[str]) -> tuple[int, str, int]:
    # Hiển thị thanh điều khiển bên trái để tìm phim, chọn mô hình và số lượng gợi ý.
    with st.sidebar:
        st.header("🎛️ Điều khiển hệ thống")
        keyword = st.text_input("Tìm kiếm theo tên phim", placeholder="Ví dụ: Jumanji, Toy Story...")
        filtered_df = df[df["display_label"].str.contains(keyword, case=False, na=False)] if keyword.strip() else df

        if filtered_df.empty:
            st.warning("Không tìm thấy phim phù hợp, đang hiển thị toàn bộ danh mục.")
            filtered_df = df

        default_pos = 0
        if not keyword.strip() and 1 in filtered_df.index:
            default_pos = filtered_df.index.get_loc(1)

        selected_idx = st.selectbox(
            f"Chọn phim ({len(filtered_df):,} phim)",
            options=filtered_df.index.tolist(),
            index=int(default_pos),
            format_func=lambda idx: df.loc[idx, "display_label"],
        )

        selected_model = st.selectbox(
            "Mô hình cho Tab Đơn lẻ",
            options=available_models,
            format_func=lambda m: MODEL_REGISTRY[m]["label"],
        )
        top_n = st.slider("Số phim gợi ý (Top N)", min_value=3, max_value=10, value=5)
        st.info(MODEL_REGISTRY[selected_model]["description"])

        st.markdown("---")
        st.caption(f"Đã nạp **{len(available_models)}/4** mô hình trên **{len(df):,}** bộ phim.")

    return int(selected_idx), selected_model, int(top_n)


def render_single_model_tab(
    selected_idx: int,
    df: pd.DataFrame,
    matrices: dict,
    selected_model: str,
    top_n: int,
) -> None:
    # Hiển thị Tab 1: Khám phá gợi ý Top N của một mô hình đơn lẻ.
    recs_df, latency_ms = recommend_by_model(
        movie_index=selected_idx,
        df=df,
        matrices=matrices,
        model_name=selected_model,
        top_n=top_n,
    )
    match_count = int(recs_df["is_genre_match"].sum())
    mean_jaccard = float(recs_df["jaccard"].mean())

    m1, m2, m3 = st.columns(3)
    m1.metric("Mô hình đang chọn", selected_model)
    m2.metric("Khớp thể loại", f"{match_count}/{top_n} phim", f"Jaccard TB: {mean_jaccard:.3f}")
    m3.metric("Thời gian phản hồi", f"{latency_ms:.3f} ms")

    for _, row in recs_df.iterrows():
        render_movie_card(row, compact=False)


def render_side_by_side_tab(
    selected_idx: int,
    df: pd.DataFrame,
    matrices: dict,
    top_n: int,
) -> None:
    # Hiển thị Tab 2: Đối chiếu song song kết quả gợi ý của cả 4 thế hệ NLP trên 4 cột.
    all_results = recommend_all_models(
        movie_index=selected_idx,
        df=df,
        matrices=matrices,
        top_n=top_n,
    )
    model_names = list(all_results.keys())
    cols = st.columns(len(model_names))

    for col, model_name in zip(cols, model_names):
        recs_df, latency_ms = all_results[model_name]
        match_count = int(recs_df["is_genre_match"].sum())
        mean_jaccard = float(recs_df["jaccard"].mean())
        with col:
            st.markdown(f"### {model_name}")
            st.caption(
                f"Match: **{match_count}/{top_n} phim** | "
                f"Jaccard: **{mean_jaccard:.3f}** | "
                f"Latency: **{latency_ms:.2f} ms**"
            )
            for _, row in recs_df.iterrows():
                render_movie_card(row, compact=True)


def render_benchmark_tab(bench_df: pd.DataFrame | None) -> None:
    # Hiển thị Tab 3: Bảng tổng hợp thực nghiệm và biểu đồ đối chiếu 4 mô hình trên tập Test.
    if bench_df is None or bench_df.empty:
        st.warning(f"Chưa tìm thấy tệp benchmark tại `{BENCHMARK_SUMMARY_PATH}`.")
        return

    st.subheader("📊 Bảng tổng hợp Thực nghiệm trên tập Test (915 phim)")
    display_cols = [
        "model",
        "embedding_dim",
        "precision_at_5_mean",
        "recall_at_5_mean",
        "ndcg_at_5_mean",
        "mean_jaccard_at_5",
        "latency_mean_ms",
        "latency_p95_ms",
        "offline_indexing_ms",
    ]
    available_cols = [c for c in display_cols if c in bench_df.columns]
    styled_df = bench_df[available_cols].rename(
        columns={
            "model": "Mô hình",
            "embedding_dim": "Số chiều",
            "precision_at_5_mean": "Precision@5",
            "recall_at_5_mean": "Recall@5",
            "ndcg_at_5_mean": "NDCG@5",
            "mean_jaccard_at_5": "Jaccard@5",
            "latency_mean_ms": "Latency TB (ms)",
            "latency_p95_ms": "Latency P95 (ms)",
            "offline_indexing_ms": "Offline Time (ms)",
        }
    )
    st.dataframe(
        styled_df.style.format(
            {
                "Precision@5": "{:.4f}",
                "Recall@5": "{:.5f}",
                "NDCG@5": "{:.4f}",
                "Jaccard@5": "{:.4f}",
                "Latency TB (ms)": "{:.3f}",
                "Latency P95 (ms)": "{:.3f}",
                "Offline Time (ms)": "{:,.1f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )
    render_benchmark_charts(bench_df)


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

    tab1, tab2, tab3 = st.tabs(
        [
            "🔍 Gợi ý Đơn lẻ (Single Model)",
            "⚖️ Đối chiếu Song song (4 Mô hình)",
            "📊 Bảng tổng hợp Thực nghiệm (Benchmark)",
        ]
    )
    with tab1:
        render_single_model_tab(selected_idx, df, matrices, selected_model, top_n)
    with tab2:
        render_side_by_side_tab(selected_idx, df, matrices, top_n)
    with tab3:
        render_benchmark_tab(get_cached_benchmark())


if __name__ == "__main__":
    main()
