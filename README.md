# 🎬 Hệ Thống Gợi Ý Phim Dựa Trên Nội Dung (MovieLens 10M + TMDb)

![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Bi--LSTM%20%2B%20Self--Attention-EE4C2C?logo=pytorch&logoColor=white)
![HuggingFace](https://img.shields.io/badge/LLM--BGE-BAAI%2Fbge--base--en--v1.5-FFD21E?logo=huggingface&logoColor=black)
![Gensim](https://img.shields.io/badge/Gensim-Doc2Vec%20PV--DBOW-success)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-TF--IDF-F7931E?logo=scikit-learn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App%20v2-FF4B4B?logo=streamlit&logoColor=white)

> **Đồ án Khai phá Dữ liệu (Data Mining) — Trường Đại học Nông Lâm TP.HCM (NLU), HK1 2026–2027.**
> Hệ thống gợi ý Top-5 phim tương đồng dựa trên cốt truyện, siêu dữ liệu sạch và tags chống rò rỉ nhãn (`No Data Leakage`), đối chiếu **4 thế hệ biểu diễn văn bản NLP** (trước và sau **Grid Search**) trên **8.685 phim sạch** từ **MovieLens 10M + TMDb**.

---

## 1. Bốn Thế Hệ Mô Hình NLP & Kết Quả Thực Nghiệm Tập Test (`n = 1,312` phim)

| Mô hình (Tối ưu Grid Search) | Nguồn văn bản | Số chiều | Test P@5 | Strict P@5 | NDCG@5 | User CoLike@5 | ILD@5 | Rare P@5 | Latency |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **TF-IDF Opt** (`ngram=(1,1), sublinear_tf`) | `enriched_clean` | 13.865 (Sparse) | 0.6677 | 0.3645 | 0.6762 | 0.0490 | **0.9122** | 0.4782 | 2.77 ms |
| **Doc2Vec Opt** (`PV-DBOW, win=10, zero-mean`) | `enriched_clean` | 256 (Dense) | 0.7072 | 0.4015 | 0.7131 | 0.0433 | 0.7244 | 0.5578 | 2.11 ms |
| **Bi-LSTM Opt** (`GloVe + Self-Attn + EarlyStop`) | `enriched_raw` | 256 (Dense) | **0.8258** | **0.5370** | **0.8265** | 0.0359 | 0.1435 | **0.7273** | **1.01 ms** |
| **LLM-BGE Opt** (`BAAI/bge-base-en-v1.5`, 3-view) | `0.50 Ov + 0.25 Meta + 0.25 Tag` | 768 (Dense) | 0.7703 | 0.4655 | 0.7757 | **0.0495** | 0.7270 | 0.6920 | 2.34 ms |

- **Bi-LSTM Opt** dẫn đầu về độ chính xác thể loại (`P@5 = 0.8258`, `Lift = 1.92x`) và độ trễ truy vấn (`1.01 ms`).
- **LLM-BGE Opt** dẫn đầu về sự đồng thuận hành vi người dùng thực tế (`User CoLike@5 = 0.0495` đối soát từ `4,400,056` lượt thích `>= 4.0 sao`), giữ độ đa dạng cao (`ILD@5 = 0.7270`) và đạt ít lỗi trượt hoàn toàn nhất (`31 / 1,312` phim).

---

## 2. Cấu trúc Thư mục (Nhánh `feat/v2-gridsearch-app`)

```text
cmu-movie-recommender/
├── app.py                              # Ứng dụng Streamlit v2 (hỗ trợ cả Opt và Base)
├── src/
│   ├── config.py                       # Cấu hình đường dẫn data_v2/, embeddings_v2/, charts_v2/
│   ├── recommender.py                  # Động cơ Cosine Similarity, L2-norm, Strict Match & Latency
│   └── ui_components.py                # Movie Cards, badge thể loại trùng, Metadata/Tags & Altair Charts
├── docs/                               # (Git-ignored) Báo cáo Word, Slide & Q&A — lưu trên Drive 06_reports/
├── data_v2/                            # (Git-ignored) movies_clean_master.csv (8,685) & file Test CSV
├── embeddings_v2/                      # (Git-ignored) 8 ma trận vector Opt & Base (.npz / .npy)
└── charts_v2/                          # (Git-ignored) Các biểu đồ fig01–fig05 & ảnh chụp demo
```

---

## 3. Hướng Dẫn Chạy Ứng Dụng Local

```powershell
# 1. Kích hoạt môi trường ảo & cài thư viện (nếu chưa cài)
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Đảm bảo đã tải đủ file vào data_v2/, embeddings_v2/ và charts_v2/ từ Drive chung
# 3. Khởi chạy ứng dụng Streamlit v2
streamlit run app.py
```

Mở trình duyệt tại `http://localhost:8501`. Trên thanh Sidebar, bạn có thể tìm kiếm trong danh mục `8.685` phim, chuyển đổi giữa phiên bản **Grid Search Tối ưu (Khuyên dùng)** hoặc **Baseline** và đối chiếu trực tiếp 4 mô hình ở **Tab 2** được sắp xếp thẳng hàng theo từng thứ hạng **TOP #1 – TOP #N**.
