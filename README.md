# Semantic Search Performance Analysis

Keyword search (TF-IDF, BM25) versus embedding-based semantic search (FAISS and Chroma) on Wikipedia pages from Google's Natural Questions, compared on result quality, query latency, storage and scalability from 20K to 250K text chunks.

This repository holds the code, results and report for *Proje 13: Büyük Ölçekli Semantik Arama ve Vektör Veritabanı*, a five-student course project.

**Research question:** How do keyword-based classical search and embedding-based semantic search differ in result quality, query time, storage needs and scalability?

## Main result (250K chunks, 500 test questions)

| System | Model | Index | Dim | Recall@10 | MRR@10 | nDCG@10 | p95 (ms) | Index (MB) |
|---|---|---|---|---|---|---|---|---|
| FAISS | EmbeddingGemma | HNSW | 768 | 0.994 | 0.919 | 0.938 | 98.4 | 797 |
| FAISS | Qwen3-Embedding-4B | HNSW | 2560 | 0.994 | 0.918 | 0.937 | 77.3 | 2506 |
| FAISS | voyage-4-nano | HNSW | 2048 | 0.976 | 0.884 | 0.907 | 42.9 | 2018 |
| FAISS | Qwen3-Embedding-0.6B | HNSW | 1024 | 0.972 | 0.869 | 0.895 | 43.7 | 1041 |
| Chroma | Qwen3-Embedding-0.6B | HNSW | 1024 | 0.958 | 0.855 | 0.881 | 62.7 | 1099 |
| BM25 | | | | 0.896 | 0.709 | 0.755 | 1.9 | 164 |
| TF-IDF | | | | 0.880 | 0.682 | 0.730 | 88.9 | 111 |

- From 20K to 250K chunks, BM25 lost 16.3 nDCG@10 points, while the best semantic models lost 5.1 to 5.5.
- BM25 answers a query about 22 times faster than the fastest semantic setup and its index is 5 to 15 times smaller.
- Cutting EmbeddingGemma vectors from 768 to 256 dimensions shrinks the index 3 times for a 0.007 nDCG@10 loss.

The full results for all 72 runs are in [`results/results.csv`](results/results.csv), and the write-up (in Turkish) is in [`report/Proje13_Rapor.pdf`](report/Proje13_Rapor.pdf).

![nDCG@10 by corpus size](results/figures/fig1_ndcg_vs_scale.png)

## Team and pipeline

| Student | Role | Code |
|---|---|---|
| 1 | Cleans the Wikipedia HTML, cuts pages into 200-word chunks, builds the 500-question test set and the nested 20K/50K/100K/250K slices | `src/s1_prepare.py` |
| 2 | Encodes chunks and queries with 4 embedding models and studies vector size (MRL) | `src/s2_embed.py` |
| 3 | Builds the vector search: FAISS Flat, HNSW and IVF, and a Chroma vector database | `src/s3_vector.py` |
| 4 | Builds the keyword baselines: TF-IDF and BM25 | `src/s4_lexical.py` |
| 5 | Shared interface, evaluation, timing, charts and error analysis | `src/common.py`, `src/s5_evaluate.py` |

Every search engine returns its top 100 chunks per question. Chunks are rolled up to pages by their best chunk score (MaxP), and the top 10 pages are scored against the answer key with [ranx](https://github.com/AmenRa/ranx).

## Repository layout

```
src/                 code, one file per student
results/results.csv  quality, latency and size for all 72 runs
results/encoding.csv encoding time per embedding model
results/errors.md    queries one system found and the other missed
results/figures/     the 6 charts used in the report
report/              the final report (PDF, Turkish)
requirements.txt
```

## Running it

The code was written for Google Colab with the data in Google Drive. `src/common.py` reads and writes everything under `/content/drive/MyDrive/BVA/data`; change `DATA` there to use another location.

```python
from google.colab import drive
drive.mount("/content/drive")
%cd /content/drive/MyDrive/BVA
!pip install -q -r requirements.txt
import sys; sys.path.append("src")
```

Run the scripts in order: `s1_prepare.py` (CPU), `s2_embed.py` (GPU), then `s5_evaluate.py`, which builds and times every engine from `s3_vector.py` and `s4_lexical.py`.

The data, embeddings and indexes (several GB) are not in this repository. `s1_prepare.py` rebuilds the data from the `google-research-datasets/natural_questions` dataset on Hugging Face, and `s2_embed.py` rebuilds the embeddings.
