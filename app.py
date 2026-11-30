"""Ứng dụng Streamlit v2: Hệ thống Gợi ý Phim Dựa trên Nội dung (4 Thế hệ NLP + Grid Search)."""

import pandas as pd
import streamlit as st

from src.config import (
    ABLATION_SUMMARY_PATH,
    BENCHMARK_SUMMARY_PATH,
    CHART_GALLERY,
    PER_GENRE_PATH,
    get_registry,
)
from src.recommender import (
    find_default_movie_index,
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
    render_side_by_side_rank_row,
    render_side_by_side_summary_row,
)


@st.cache_data(show_spinner="Đang nạp danh mục 8.685 phim sạch...")
def get_cached_catalog() -> pd.DataFrame:
    # Nạp và lưu đệm danh mục movies_clean_master.csv (8.685 phim) vào bộ nhớ.
    return load_movies_catalog()


@st.cache_resource(show_spinner="Đang nạp ma trận vector của 4 thế hệ NLP...")
def get_cached_matrices(mode: str) -> dict:
    # Nạp và lưu đệm bộ ma trận (Opt hoặc Base) vào RAM để truy xuất tức thời trong vài mili-giây.
    return load_all_matrices(mode=mode)


@st.cache_data(show_spinner="Đang nạp số liệu Benchmark tập Test...")
def get_cached_benchmark() -> tuple[pd.DataFrame | None, pd.DataFrame | None, pd.DataFrame | None]:
    # Đọc các tệp benchmark_test_4models.csv, ablation_gridsearch_test.csv và per_genre_test.csv.
    bench = pd.read_csv(BENCHMARK_SUMMARY_PATH) if BENCHMARK_SUMMARY_PATH.exists() else None
    ablation = pd.read_csv(ABLATION_SUMMARY_PATH) if ABLATION_SUMMARY_PATH.exists() else None
    per_genre = pd.read_csv(PER_GENRE_PATH).rename(columns={"Unnamed: 0": "Thể loại"}) if PER_GENRE_PATH.exists() else None
    return bench, ablation, per_genre


def render_sidebar(df: pd.DataFrame) -> tuple[int, str, str, int, str]:
    # Hiển thị thanh điều khiển gọn sạch gồm chế độ Opt/Base, hộp tìm kiếm phim và chọn mô hình.
    with st.sidebar:
        st.header("🎛️ Điều khiển Hệ thống")
        mode_choice = st.radio(
            "Phiên bản ma trận nhúng",
            options=["opt", "base"],
            format_func=lambda m: "Grid Search Tối ưu (Khuyên dùng)" if m == "opt" else "Baseline (Trước Grid Search)",
        )
        mode_label = "Grid Search Opt" if mode_choice == "opt" else "Baseline"

        matrices = get_cached_matrices(mode_choice)
        available_models = list(matrices.keys())
        registry = get_registry(mode_choice)

        keyword = st.text_input("Tìm kiếm theo tên phim", placeholder="Ví dụ: Jumanji, Toy Story, Snow White...")
        filtered_df = (
            df[df["display_label"].str.contains(keyword.strip(), case=False, na=False, regex=False)]
            if keyword.strip()
            else df
        )

        if filtered_df.empty:
            st.warning("Không tìm thấy phim khớp từ khóa, đang hiển thị toàn bộ danh mục.")
            filtered_df = df

        options = filtered_df.index.tolist()
        default_idx = find_default_movie_index(df)
        default_pos = options.index(default_idx) if default_idx in options else 0

        selected_idx = st.selectbox(
            f"Chọn phim ({len(filtered_df):,} / {len(df):,} phim)",
            options=options,
            index=default_pos,
            format_func=lambda idx: df.loc[idx, "display_label"],
        )

        selected_model = st.selectbox(
            "Mô hình ở Tab Đơn lẻ",
            options=available_models,
            format_func=lambda m: registry[m]["label"],
        )
        top_n = st.slider("Số phim gợi ý (Top N)", min_value=3, max_value=10, value=5)
        st.info(registry[selected_model]["description"])

        st.markdown("---")
        st.caption(
            f"Chế độ **{mode_label}**: đã nạp **{len(available_models)}/4** mô hình trên "
            f"**{len(df):,}** phim sạch (`Train=6,083 | Val=1,290 | Test=1,312`)."
        )

    return int(selected_idx), mode_choice, selected_model, int(top_n), mode_label


def render_single_model_tab(
    selected_idx: int,
    df: pd.DataFrame,
    matrices: dict,
    selected_model: str,
    top_n: int,
) -> None:
    # Hiển thị Tab 1: Gợi ý Top N của một mô hình đơn lẻ kèm khớp thể loại, Strict Match và độ trễ.
    recs_df, latency_ms = recommend_by_model(
        movie_index=selected_idx,
        df=df,
        matrices=matrices,
        model_name=selected_model,
        top_n=top_n,
    )
    match_count = int(recs_df["is_genre_match"].sum())
    strict_count = int(recs_df["is_strict_match"].sum())
    mean_jaccard = float(recs_df["jaccard"].mean())

    m1, m2, m3 = st.columns(3)
    m1.metric("Mô hình đang chọn", selected_model)
    m2.metric("Khớp thể loại (P@N)", f"{match_count}/{top_n} phim", f"Strict: {strict_count}/{top_n} | Jac TB: {mean_jaccard:.3f}")
    m3.metric("Thời gian phản hồi", f"{latency_ms:.3f} ms")

    for _, row in recs_df.iterrows():
        render_movie_card(row)


def render_side_by_side_tab(
    selected_idx: int,
    df: pd.DataFrame,
    matrices: dict,
    top_n: int,
) -> None:
    # Hiển thị Tab 2 theo từng thứ hạng TOP #1..N, mỗi hàng 4 thẻ thẳng hàng giúp đối chiếu trực diện không bị lùi thụt.
    all_results = recommend_all_models(
        movie_index=selected_idx,
        df=df,
        matrices=matrices,
        top_n=top_n,
    )
    render_side_by_side_summary_row(all_results, top_n)
    for rank in range(1, top_n + 1):
        render_side_by_side_rank_row(rank, all_results)


def render_benchmark_tab(
    bench_df: pd.DataFrame | None,
    ablation_df: pd.DataFrame | None,
    per_genre_df: pd.DataFrame | None,
) -> None:
    # Hiển thị Tab 3: KPI tổng quan, bảng benchmark 9 mô hình trên Test (1.312 phim), biểu đồ Altair và thư viện hình.
    if bench_df is None or bench_df.empty:
        st.warning(f"Chưa tìm thấy tệp benchmark tại `{BENCHMARK_SUMMARY_PATH}`.")
        return

    st.subheader("📊 Tổng hợp Thực nghiệm trên Tập Test Độc lập (n = 1,312 phim | 19 thể loại)")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Chuẩn Thể loại #1", "Bi-LSTM Opt", "P@5 = 0.8258 | NDCG = 0.8265")
    k2.metric("Hành vi User #1", "LLM-BGE Opt", "CoLike = 0.0495 | TagJac = 0.0672")
    k3.metric("Ít ca lỗi P@5=0", "LLM-BGE: 31", "Chỉ 2.36% trên 1,312 Test")
    k4.metric("Đa dạng & Nhanh #1", "TF-IDF Opt", "ILD = 0.9122 | Offline 0.69s")

    display_cols = [
        "model",
        "test_p5",
        "test_strict_p5",
        "test_ndcg5",
        "test_mrr5",
        "user_colike_cos5",
        "ild5",
        "rare_mean_p5",
        "n_zero_p5_queries",
        "latency_mean_ms",
        "offline_indexing_s",
        "lift_vs_random",
    ]
    available_cols = [c for c in display_cols if c in bench_df.columns]
    styled_df = bench_df[available_cols].rename(
        columns={
            "model": "Mô hình",
            "test_p5": "P@5",
            "test_strict_p5": "Strict P@5",
            "test_ndcg5": "NDCG@5",
            "test_mrr5": "MRR@5",
            "user_colike_cos5": "User CoLike@5",
            "ild5": "ILD@5",
            "rare_mean_p5": "Rare P@5",
            "n_zero_p5_queries": "Ca P@5=0",
            "latency_mean_ms": "Latency (ms)",
            "offline_indexing_s": "Offline (s)",
            "lift_vs_random": "Lift vs Random",
        }
    )
    st.dataframe(
        styled_df.style.format(
            {
                "P@5": "{:.4f}",
                "Strict P@5": "{:.4f}",
                "NDCG@5": "{:.4f}",
                "MRR@5": "{:.4f}",
                "User CoLike@5": "{:.4f}",
                "ILD@5": "{:.4f}",
                "Rare P@5": "{:.4f}",
                "Latency (ms)": "{:.2f}",
                "Offline (s)": "{:.2f}",
                "Lift vs Random": "{:.2f}x",
            },
            na_rep="—",
        ),
        use_container_width=True,
        hide_index=True,
    )

    render_benchmark_charts(bench_df, ablation_df)

    if per_genre_df is not None and not per_genre_df.empty:
        with st.expander("🎯 Bảng P@5 chi tiết theo 19 Thể loại (Hiếm vs. Phổ biến) trên Tập Test"):
            cols_pg = [c for c in ["Thể loại", "test_support", "TF-IDF Opt", "Doc2Vec Opt", "Bi-LSTM Opt", "LLM-BGE Opt"] if c in per_genre_df.columns]
            st.dataframe(per_genre_df[cols_pg], use_container_width=True, hide_index=True)

    with st.expander("🖼️ Thư viện Biểu đồ Thực nghiệm Báo cáo (fig01 – fig05)"):
        for title, img_path in CHART_GALLERY:
            if img_path.exists():
                st.markdown(f"**{title}**")
                st.image(str(img_path), use_container_width=True)


def main() -> None:
    # Khởi chạy giao diện chính của ứng dụng Streamlit v2 đối chiếu 4 thế hệ NLP.
    st.set_page_config(
        page_title="MovieLens 10M Content-Based Recommender (v2)",
        page_icon="🎬",
        layout="wide",
    )
    inject_custom_css()

    st.title("🎬 Hệ thống Gợi ý Phim Dựa trên Nội dung (4 Thế hệ NLP + Grid Search)")
    st.caption(
        "Thực nghiệm đối chiếu TF-IDF, Doc2Vec, Bi-LSTM (GloVe + Self-Attention) và LLM-BGE (BAAI/bge-base-en-v1.5) "
        "trên 8.685 phim sạch hợp nhất từ MovieLens 10M + TMDb."
    )

    df = get_cached_catalog()
    selected_idx, mode_choice, selected_model, top_n, mode_label = render_sidebar(df)
    matrices = get_cached_matrices(mode_choice)

    if not matrices:
        st.error("Chưa tìm thấy ma trận vector trong thư mục `embeddings_v2/`.")
        st.stop()

    render_query_movie_banner(df.iloc[selected_idx], mode_label=mode_label)
    bench_df, ablation_df, per_genre_df = get_cached_benchmark()

    tab1, tab2, tab3 = st.tabs(
        [
            "🔍 Gợi ý Đơn lẻ (Single Model)",
            "⚖️ Đối chiếu Song song (Theo từng Top #1–#N)",
            "📊 Bảng Tổng hợp Thực nghiệm (Test 1,312 phim)",
        ]
    )
    with tab1:
        render_single_model_tab(selected_idx, df, matrices, selected_model, top_n)
    with tab2:
        render_side_by_side_tab(selected_idx, df, matrices, top_n)
    with tab3:
        render_benchmark_tab(bench_df, ablation_df, per_genre_df)


if __name__ == "__main__":
    main()
