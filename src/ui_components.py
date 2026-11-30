"""Thành phần giao diện Streamlit (v2) hiển thị Movie Cards, lưới so sánh theo Top và biểu đồ Benchmark."""

import html
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from src.config import get_model_accent


def inject_custom_css() -> None:
    # Tiêm CSS tùy chỉnh một dòng giúp thẻ phim, lưới đối chiếu 4 cột theo Top thẳng hàng và không lỗi HTML.
    css = (
        "<style>"
        ".movie-card{border:1px solid rgba(128,128,128,0.25);border-radius:12px;padding:14px 16px;margin-bottom:12px;background-color:rgba(255,255,255,0.03);}"
        ".movie-title{font-size:1.03rem;font-weight:700;margin-bottom:4px;}"
        ".movie-meta{font-size:0.84rem;opacity:0.88;margin-bottom:8px;}"
        ".genre-badge{display:inline-block;padding:2px 8px;margin:2px 4px 2px 0;border-radius:999px;font-size:0.72rem;font-weight:500;border:1px solid rgba(128,128,128,0.35);background-color:rgba(128,128,128,0.12);}"
        ".genre-badge-match{display:inline-block;padding:2px 8px;margin:2px 4px 2px 0;border-radius:999px;font-size:0.72rem;font-weight:600;color:#0f5132;border:1px solid #198754;background-color:#d1e7dd;}"
        ".sim-pill{display:inline-block;padding:2px 8px;border-radius:999px;font-size:0.75rem;font-weight:700;color:#084298;background-color:#cfe2ff;border:1px solid #9ec5fe;}"
        ".strict-pill{display:inline-block;padding:2px 6px;margin-left:4px;border-radius:999px;font-size:0.70rem;font-weight:600;color:#664d03;background-color:#fff3cd;border:1px solid #ffecb5;}"
        ".model-pill{display:inline-block;padding:2px 8px;border-radius:6px;font-size:0.72rem;font-weight:700;color:#ffffff;}"
        ".plot-snippet{font-size:0.85rem;line-height:1.45;margin-top:8px;opacity:0.92;}"
        ".meta-snippet{font-size:0.79rem;line-height:1.4;margin-top:6px;padding:5px 8px;border-radius:6px;background-color:rgba(100,116,139,0.10);}"
        ".cmp-grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;align-items:stretch;margin-bottom:14px;}"
        "@media (max-width:1050px){.cmp-grid{grid-template-columns:repeat(2,minmax(0,1fr));}}"
        ".cmp-hdr-card{display:flex;flex-direction:column;justify-content:space-between;height:100%;box-sizing:border-box;border:1px solid rgba(128,128,128,0.28);border-radius:10px;padding:10px 12px;background-color:rgba(255,255,255,0.03);}"
        ".cmp-hdr-title{font-size:1.05rem;font-weight:700;margin-bottom:4px;}"
        ".cmp-hdr-stats{font-size:0.80rem;line-height:1.45;opacity:0.90;}"
        ".rank-banner{display:flex;align-items:center;justify-content:space-between;padding:7px 14px;margin:10px 0 8px 0;border-radius:8px;border-left:4px solid #3B82F6;background:linear-gradient(90deg,rgba(59,130,246,0.14),rgba(15,118,110,0.04));font-weight:700;font-size:0.96rem;}"
        ".cmp-card{display:flex;flex-direction:column;height:100%;box-sizing:border-box;border:1px solid rgba(128,128,128,0.28);border-radius:10px;padding:11px 12px;background-color:rgba(255,255,255,0.03);}"
        ".cmp-top-row{display:flex;align-items:center;justify-content:space-between;gap:6px;margin-bottom:7px;}"
        ".cmp-title{font-size:0.95rem;font-weight:700;line-height:1.32;min-height:2.64em;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden;margin-bottom:5px;}"
        ".cmp-match-line{font-size:0.78rem;opacity:0.88;min-height:1.6em;display:flex;align-items:center;flex-wrap:wrap;gap:4px;margin-bottom:6px;}"
        ".cmp-genres{min-height:48px;margin-bottom:7px;}"
        ".cmp-plot{font-size:0.80rem;line-height:1.42;opacity:0.88;display:-webkit-box;-webkit-line-clamp:3;-webkit-box-orient:vertical;overflow:hidden;margin-top:auto;padding-top:4px;border-top:1px dashed rgba(128,128,128,0.22);}"
        "</style>"
    )
    st.markdown(css, unsafe_allow_html=True)


def format_genre_badges_html(genres: list[str], matched_genres: set[str] | None = None, max_badges: int | None = None) -> str:
    # Tạo chuỗi HTML các badge thể loại, tô màu xanh cho những thể loại trùng khớp với phim truy vấn.
    if not genres:
        return '<span class="genre-badge">Chưa phân loại</span>'
    matched = matched_genres or set()
    ordered = sorted(genres, key=lambda g: (0 if g in matched else 1, g))
    display_genres = ordered[:max_badges] if max_badges else ordered
    parts = []
    for genre in display_genres:
        safe_genre = html.escape(genre)
        css_class = "genre-badge-match" if genre in matched else "genre-badge"
        prefix = "✓ " if genre in matched else ""
        parts.append(f'<span class="{css_class}">{prefix}{safe_genre}</span>')
    if max_badges and len(ordered) > max_badges:
        parts.append(f'<span class="genre-badge">+{len(ordered) - max_badges}</span>')
    return "".join(parts)


def truncate_text(text: str, max_chars: int = 220) -> str:
    # Rút gọn đoạn văn bản dài theo số ký tự tối đa để giữ giao diện thẻ gọn gàng.
    cleaned = " ".join(str(text).split())
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 3].rstrip() + "..."


def render_query_movie_banner(movie_row: pd.Series, mode_label: str) -> None:
    # Hiển thị thẻ thông tin của phim đang tra cứu cùng cốt truyện, metadata và tags sạch (anti-leakage).
    title = html.escape(str(movie_row["title_clean"]))
    year = int(movie_row["release_year"])
    split_tag = html.escape(str(movie_row.get("split", "")).upper())
    badges_html = format_genre_badges_html(movie_row["genre_list"], set(movie_row["genre_list"]))
    overview = html.escape(str(movie_row["overview"]))
    meta_txt = str(movie_row.get("meta_text", "")).strip()
    tags_txt = str(movie_row.get("clean_tags_text", "")).strip()

    extra_parts = []
    if meta_txt:
        extra_parts.append(f"<strong>Metadata TMDb:</strong> {html.escape(truncate_text(meta_txt, 170))}")
    if tags_txt:
        extra_parts.append(f"<strong>Tags sạch (đã lọc rò rỉ):</strong> {html.escape(truncate_text(tags_txt, 160))}")
    extra_html = f'<div class="meta-snippet">{" &nbsp;|&nbsp; ".join(extra_parts)}</div>' if extra_parts else ""

    html_block = "".join(
        [
            '<div class="movie-card">',
            f'<div class="movie-title">🎬 Phim đang tra cứu: {title} ({year})',
            f'<span class="genre-badge" style="margin-left:8px;">Tập: {split_tag}</span>',
            f'<span class="sim-pill" style="margin-left:6px;">{html.escape(mode_label)}</span></div>',
            f'<div style="margin:6px 0 8px 0;">{badges_html}</div>',
            f'<div class="plot-snippet"><strong>Cốt truyện:</strong> {overview}</div>',
            extra_html,
            "</div>",
        ]
    )
    st.markdown(html_block, unsafe_allow_html=True)


def render_movie_card(rec_row: pd.Series) -> None:
    # Hiển thị thẻ chi tiết một phim gợi ý trong Tab Đơn lẻ kèm Cosine (%), Strict Match, thể loại và metadata/tags.
    rank = int(rec_row["rank"])
    title = html.escape(str(rec_row["title"]))
    year = int(rec_row["release_year"])
    sim_pct = float(rec_row["similarity_pct"])
    matched = set(rec_row["matched_genres"])
    is_strict = bool(rec_row.get("is_strict_match", False))
    badges_html = format_genre_badges_html(rec_row["genre_list"], matched)
    snippet = html.escape(truncate_text(str(rec_row["overview"]), max_chars=240))
    strict_html = '<span class="strict-pill">Strict (Jac≥0.5)</span>' if is_strict else ""

    meta_txt = str(rec_row.get("meta_text", "")).strip()
    tags_txt = str(rec_row.get("clean_tags_text", "")).strip()
    hints = []
    if meta_txt:
        hints.append(f"<strong>Meta:</strong> {html.escape(truncate_text(meta_txt, 90))}")
    if tags_txt:
        hints.append(f"<strong>Tags:</strong> {html.escape(truncate_text(tags_txt, 95))}")
    tags_html = f'<div class="meta-snippet">{" &nbsp;|&nbsp; ".join(hints)}</div>' if hints else ""

    card_html = "".join(
        [
            '<div class="movie-card">',
            f'<div class="movie-title">#{rank}. {title} ({year})</div>',
            '<div class="movie-meta">',
            f'<span class="sim-pill">Cosine: {sim_pct:.2f}%</span>',
            strict_html,
            f'<span style="margin-left:8px;">Khớp: <strong>{len(matched)}</strong> thể loại (Jac: {float(rec_row["jaccard"]):.2f})</span>',
            "</div>",
            f"<div>{badges_html}</div>",
            f'<div class="plot-snippet">{snippet}</div>',
            tags_html,
            "</div>",
        ]
    )
    st.markdown(card_html, unsafe_allow_html=True)


def render_side_by_side_summary_row(all_results: dict[str, tuple[pd.DataFrame, float]], top_n: int) -> None:
    # Hiển thị hàng thẻ tóm tắt tổng quan 4 mô hình (Match, Strict, Jaccard, Latency) thẳng hàng ở đầu Tab 2.
    cards_html = []
    for model_name, (recs_df, latency_ms) in all_results.items():
        accent = get_model_accent(model_name)
        match_count = int(recs_df["is_genre_match"].sum())
        strict_count = int(recs_df["is_strict_match"].sum())
        mean_jaccard = float(recs_df["jaccard"].mean())
        cards_html.append(
            "".join(
                [
                    f'<div class="cmp-hdr-card" style="border-top:4px solid {accent};">',
                    f'<div class="cmp-hdr-title" style="color:{accent};">{html.escape(model_name)}</div>',
                    f'<div class="cmp-hdr-stats">Khớp: <strong>{match_count}/{top_n}</strong> &nbsp;|&nbsp; Strict: <strong>{strict_count}/{top_n}</strong><br>'
                    f'Jaccard TB: <strong>{mean_jaccard:.3f}</strong> &nbsp;|&nbsp; <strong>{latency_ms:.2f} ms</strong></div>',
                    "</div>",
                ]
            )
        )
    st.markdown(f'<div class="cmp-grid">{"".join(cards_html)}</div>', unsafe_allow_html=True)


def render_side_by_side_rank_row(rank: int, all_results: dict[str, tuple[pd.DataFrame, float]]) -> None:
    # Hiển thị dải phân cách TOP #rank và đúng 4 thẻ gợi ý ở hạng đó trên cùng một hàng CSS Grid thẳng tắp.
    st.markdown(
        f'<div class="rank-banner"><span>🏆 TOP #{rank} — Đối chiếu kết quả xếp hạng thứ {rank} của 4 mô hình</span>'
        f'<span style="font-size:0.80rem;font-weight:500;opacity:0.82;">TF-IDF &nbsp;|&nbsp; Doc2Vec &nbsp;|&nbsp; Bi-LSTM &nbsp;|&nbsp; LLM-BGE</span></div>',
        unsafe_allow_html=True,
    )
    cards_html = []
    for model_name, (recs_df, _) in all_results.items():
        if rank > len(recs_df):
            continue
        row = recs_df.iloc[rank - 1]
        accent = get_model_accent(model_name)
        title = html.escape(str(row["title"]))
        year = int(row["release_year"])
        sim_pct = float(row["similarity_pct"])
        matched = set(row["matched_genres"])
        is_strict = bool(row.get("is_strict_match", False))
        strict_html = '<span class="strict-pill">Strict</span>' if is_strict else ""
        badges_html = format_genre_badges_html(row["genre_list"], matched, max_badges=4)
        snippet = html.escape(truncate_text(str(row["overview"]), max_chars=135))
        cards_html.append(
            "".join(
                [
                    f'<div class="cmp-card" style="border-top:3px solid {accent};">',
                    '<div class="cmp-top-row">',
                    f'<span class="model-pill" style="background-color:{accent};">{html.escape(model_name)}</span>',
                    f'<span class="sim-pill">{sim_pct:.1f}%</span>',
                    "</div>",
                    f'<div class="cmp-title" title="{title} ({year})">{title} ({year})</div>',
                    f'<div class="cmp-match-line"><span>Khớp <strong>{len(matched)}</strong> thể loại (Jac: {float(row["jaccard"]):.2f})</span>{strict_html}</div>',
                    f'<div class="cmp-genres">{badges_html}</div>',
                    f'<div class="cmp-plot">{snippet}</div>',
                    "</div>",
                ]
            )
        )
    st.markdown(f'<div class="cmp-grid">{"".join(cards_html)}</div>', unsafe_allow_html=True)


def render_benchmark_charts(bench_df: pd.DataFrame, ablation_df: pd.DataFrame | None = None) -> None:
    # Vẽ các biểu đồ tương tác Altair so sánh hiệu năng Test, cân bằng User CoLike và mức cải thiện Grid Search.
    opt_df = bench_df[bench_df["model"].str.endswith("Opt")].copy()
    quality_long = opt_df.melt(
        id_vars=["model"],
        value_vars=["test_p5", "test_strict_p5", "test_ndcg5", "rare_mean_p5"],
        var_name="metric",
        value_name="score",
    )
    metric_labels = {
        "test_p5": "Precision@5",
        "test_strict_p5": "Strict P@5",
        "test_ndcg5": "NDCG@5",
        "rare_mean_p5": "Rare Genre P@5",
    }
    quality_long["metric"] = quality_long["metric"].map(metric_labels)

    bar_chart = (
        alt.Chart(quality_long)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("metric:N", title="Chỉ số chất lượng xếp hạng", sort=list(metric_labels.values())),
            y=alt.Y("score:Q", title="Điểm trung bình trên Test (1,312 phim)", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("model:N", title="Mô hình Tối ưu"),
            xOffset="model:N",
            tooltip=["model:N", "metric:N", alt.Tooltip("score:Q", format=".4f")],
        )
        .properties(height=360, title="1. Chất lượng Gợi ý Top-5 của 4 Mô hình Tối ưu (Grid Search)")
    )

    scatter_df = bench_df[bench_df["model"] != "Random Baseline"].copy()
    scatter_df["Nhóm"] = scatter_df["model"].apply(lambda m: "Grid Search Opt" if str(m).endswith("Opt") else "Baseline")
    tradeoff_chart = (
        alt.Chart(scatter_df)
        .mark_circle(opacity=0.88, stroke="black", strokeWidth=1)
        .encode(
            x=alt.X("test_ndcg5:Q", title="Độ chuẩn thể loại (Test NDCG@5)", scale=alt.Scale(domain=[0.5, 0.88])),
            y=alt.Y("user_colike_cos5:Q", title="Đồng thuận hành vi User CoLike@5"),
            size=alt.Size("ild5:Q", title="Độ đa dạng ILD@5", scale=alt.Scale(range=[120, 650])),
            color=alt.Color("Nhóm:N", scale=alt.Scale(domain=["Baseline", "Grid Search Opt"], range=["#94A3B8", "#0F766E"])),
            tooltip=[
                "model:N",
                alt.Tooltip("test_ndcg5:Q", title="NDCG@5", format=".4f"),
                alt.Tooltip("test_strict_p5:Q", title="Strict P@5", format=".4f"),
                alt.Tooltip("user_colike_cos5:Q", title="User CoLike@5", format=".4f"),
                alt.Tooltip("ild5:Q", title="ILD@5", format=".4f"),
                alt.Tooltip("latency_mean_ms:Q", title="Latency (ms)", format=".2f"),
            ],
        )
        .properties(height=360, title="2. Đánh đổi Chuẩn Thể loại (NDCG@5) vs. Thị hiếu Người xem (CoLike@5)")
    )

    col1, col2 = st.columns(2)
    with col1:
        st.altair_chart(bar_chart, use_container_width=True)
    with col2:
        st.altair_chart(tradeoff_chart, use_container_width=True)

    if ablation_df is not None and not ablation_df.empty:
        ab_long = ablation_df.melt(
            id_vars=["opt_model", "mechanism"],
            value_vars=["delta_p5", "delta_strict", "delta_ndcg5"],
            var_name="delta_metric",
            value_name="delta_value",
        )
        ab_map = {
            "delta_p5": "Δ Precision@5",
            "delta_strict": "Δ Strict P@5",
            "delta_ndcg5": "Δ NDCG@5",
        }
        ab_long["delta_metric"] = ab_long["delta_metric"].map(ab_map)
        ab_chart = (
            alt.Chart(ab_long)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("opt_model:N", title="Mô hình sau Grid Search", sort=["TF-IDF Opt", "Doc2Vec Opt", "Bi-LSTM Opt", "LLM-BGE Opt"]),
                y=alt.Y("delta_value:Q", title="Mức tăng tuyệt đối so với Baseline"),
                color=alt.Color("delta_metric:N", title="Chỉ số tăng trưởng"),
                xOffset="delta_metric:N",
                tooltip=["opt_model:N", "mechanism:N", "delta_metric:N", alt.Tooltip("delta_value:Q", format="+.4f")],
            )
            .properties(height=300, title="3. Mức Cải thiện của Grid Search (Baseline → Optimized trên Tập Test)")
        )
        st.altair_chart(ab_chart, use_container_width=True)
