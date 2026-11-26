"""Reusable Streamlit UI components for Movie Cards, genre badges, and charts."""

import html
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st


def inject_custom_css() -> None:
    # Tiêm CSS tùy chỉnh để hiển thị Movie Cards và badge thể loại trùng khớp trực quan.
    st.markdown(
        """
        <style>
        .movie-card {
            border: 1px solid rgba(128, 128, 128, 0.25);
            border-radius: 12px;
            padding: 14px 16px;
            margin-bottom: 12px;
            background-color: rgba(255, 255, 255, 0.03);
        }
        .movie-card-compact {
            border: 1px solid rgba(128, 128, 128, 0.25);
            border-radius: 10px;
            padding: 10px 12px;
            margin-bottom: 10px;
            background-color: rgba(255, 255, 255, 0.03);
        }
        .movie-title {
            font-size: 1.05rem;
            font-weight: 700;
            margin-bottom: 4px;
        }
        .movie-meta {
            font-size: 0.85rem;
            opacity: 0.85;
            margin-bottom: 8px;
        }
        .genre-badge {
            display: inline-block;
            padding: 2px 8px;
            margin: 2px 4px 2px 0;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 500;
            border: 1px solid rgba(128, 128, 128, 0.35);
            background-color: rgba(128, 128, 128, 0.12);
        }
        .genre-badge-match {
            display: inline-block;
            padding: 2px 8px;
            margin: 2px 4px 2px 0;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 600;
            color: #0f5132;
            border: 1px solid #198754;
            background-color: #d1e7dd;
        }
        .sim-pill {
            display: inline-block;
            padding: 2px 9px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
            color: #084298;
            background-color: #cfe2ff;
            border: 1px solid #9ec5fe;
        }
        .plot-snippet {
            font-size: 0.86rem;
            line-height: 1.45;
            margin-top: 8px;
            opacity: 0.9;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def format_genre_badges_html(genres: list[str], matched_genres: set[str] | None = None) -> str:
    # Tạo chuỗi HTML các badge thể loại, tô màu xanh cho những thể loại trùng với phim gốc.
    if not genres:
        return '<span class="genre-badge">Chưa phân loại</span>'
    matched = matched_genres or set()
    parts = []
    for genre in genres:
        safe_genre = html.escape(genre)
        css_class = "genre-badge-match" if genre in matched else "genre-badge"
        prefix = "✓ " if genre in matched else ""
        parts.append(f'<span class="{css_class}">{prefix}{safe_genre}</span>')
    return "".join(parts)


def truncate_text(text: str, max_chars: int = 220) -> str:
    # Cắt ngắn đoạn tóm tắt cốt truyện theo số ký tự tối đa để hiển thị gọn trên thẻ phim.
    cleaned = " ".join(str(text).split())
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 3].rstrip() + "..."


def render_query_movie_banner(movie_row: pd.Series) -> None:
    # Hiển thị thông tin chi tiết của bộ phim đang được chọn làm truy vấn đầu vào.
    title = html.escape(str(movie_row["title_clean"]))
    year = int(movie_row["release_year"])
    split_tag = html.escape(str(movie_row.get("split", "")).upper())
    badges_html = format_genre_badges_html(movie_row["genre_list"], set(movie_row["genre_list"]))
    overview = html.escape(str(movie_row["overview"]))

    st.markdown(
        f"""
        <div class="movie-card">
            <div class="movie-title">🎬 Phim đang tra cứu: {title} ({year})
                <span class="genre-badge" style="margin-left:8px;">Tập: {split_tag}</span>
            </div>
            <div style="margin: 6px 0 8px 0;">{badges_html}</div>
            <div class="plot-snippet"><strong>Cốt truyện:</strong> {overview}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_movie_card(rec_row: pd.Series, compact: bool = False) -> None:
    # Hiển thị một thẻ phim gợi ý (Movie Card) kèm Cosine %, thể loại trùng khớp và tóm tắt.
    rank = int(rec_row["rank"])
    title = html.escape(str(rec_row["title"]))
    year = int(rec_row["release_year"])
    sim_pct = float(rec_row["similarity_pct"])
    matched = set(rec_row["matched_genres"])
    badges_html = format_genre_badges_html(rec_row["genre_list"], matched)
    max_chars = 130 if compact else 240
    snippet = html.escape(truncate_text(str(rec_row["overview"]), max_chars=max_chars))
    card_class = "movie-card-compact" if compact else "movie-card"

    st.markdown(
        f"""
        <div class="{card_class}">
            <div class="movie-title">#{rank}. {title} ({year})</div>
            <div class="movie-meta">
                <span class="sim-pill">Cosine: {sim_pct:.2f}%</span>
                <span style="margin-left:8px;">Khớp thể loại: <strong>{len(matched)}</strong></span>
            </div>
            <div>{badges_html}</div>
            <div class="plot-snippet">{snippet}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_benchmark_charts(bench_df: pd.DataFrame) -> None:
    # Vẽ biểu đồ đối chiếu chất lượng (Precision@5, NDCG@5, Jaccard@5) và Trade-off độ trễ.
    quality_long = bench_df.melt(
        id_vars=["model"],
        value_vars=["precision_at_5_mean", "ndcg_at_5_mean", "mean_jaccard_at_5"],
        var_name="metric",
        value_name="score",
    )
    metric_labels = {
        "precision_at_5_mean": "Precision@5",
        "ndcg_at_5_mean": "NDCG@5",
        "mean_jaccard_at_5": "Jaccard@5",
    }
    quality_long["metric"] = quality_long["metric"].map(metric_labels)

    bar_chart = (
        alt.Chart(quality_long)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("metric:N", title="Chỉ số đánh giá"),
            y=alt.Y("score:Q", title="Điểm trung bình", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("model:N", title="Mô hình"),
            xOffset="model:N",
            tooltip=["model:N", "metric:N", alt.Tooltip("score:Q", format=".4f")],
        )
        .properties(height=360, title="So sánh chất lượng gợi ý Top 5 giữa 4 thế hệ NLP")
    )

    tradeoff_chart = (
        alt.Chart(bench_df)
        .mark_circle(size=220)
        .encode(
            x=alt.X("latency_mean_ms:Q", title="Online Latency trung bình (ms)"),
            y=alt.Y("precision_at_5_mean:Q", title="Precision@5", scale=alt.Scale(domain=[0.4, 0.9])),
            color=alt.Color("model:N", title="Mô hình"),
            tooltip=[
                "model:N",
                alt.Tooltip("precision_at_5_mean:Q", title="Precision@5", format=".4f"),
                alt.Tooltip("ndcg_at_5_mean:Q", title="NDCG@5", format=".4f"),
                alt.Tooltip("latency_mean_ms:Q", title="Latency (ms)", format=".3f"),
                alt.Tooltip("offline_indexing_ms:Q", title="Offline Time (ms)", format=".1f"),
            ],
        )
        .properties(height=360, title="Đánh đổi Độ chính xác (Precision@5) vs. Độ trễ (ms)")
    )

    col1, col2 = st.columns(2)
    with col1:
        st.altair_chart(bar_chart, use_container_width=True)
    with col2:
        st.altair_chart(tradeoff_chart, use_container_width=True)
