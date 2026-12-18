import argparse
import gc
import json
import os
import subprocess
import sys
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ranx import Qrels, Run, evaluate

sys.path.append(os.path.dirname(__file__))
from common import DATA, SEED, SLICES, TOP_K, EVAL_K, Retriever, load_chunks, load_queries, slice_of

RESULTS_DIR = "/content/drive/MyDrive/BVA/results"
RESULTS_CSV = f"{RESULTS_DIR}/results.csv"
ENCODING_CSV = f"{RESULTS_DIR}/encoding.csv"
ERRORS_MD = f"{RESULTS_DIR}/errors.md"
LOCAL_RUNS_DIR = "/content/runs"
MODEL_KEYS = ["qwen06", "gemma", "voyage", "qwen4b"]
MRL_DIMS = [512, 256, 128]

RESULTS_COLS = [
    "system", "model", "index", "dim", "slice_k", "n_chunks",
    "recall10", "mrr10", "ndcg10",
    "p50_ms", "p95_ms", "qps",
    "build_s", "index_mb", "ram_mb",
]
ENCODING_COLS = ["model", "dim", "n_chunks", "encode_seconds", "chunks_per_sec"]


def load_qrels(path: str = f"{DATA}/qrels.tsv") -> Qrels:
    df = pd.read_csv(path, sep="\t")
    qrels_dict = {}
    for row in df.itertuples(index=False):
        qrels_dict.setdefault(str(row.query_id), {})[str(row.doc_id)] = int(row.score)
    return Qrels(qrels_dict)


def maxp_aggregate(
    hits: list[tuple[str, float]],
    chunk_to_doc: dict[str, str],
    eval_k: int = EVAL_K,
) -> list[tuple[str, float]]:
    doc_scores: dict[str, float] = {}
    for cid, score in hits:
        did = chunk_to_doc.get(cid, cid.rsplit("_c", 1)[0])
        sc = float(score)
        if did not in doc_scores or sc > doc_scores[did]:
            doc_scores[did] = sc
    ranked = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)
    return ranked[:eval_k]


def append_result(row: dict, csv_path: str = RESULTS_CSV) -> None:
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    df_row = pd.DataFrame([[row[c] for c in RESULTS_COLS]], columns=RESULTS_COLS)
    write_header = not os.path.exists(csv_path)
    df_row.to_csv(csv_path, mode="a", header=write_header, index=False)


def completed_keys(csv_path: str) -> set[tuple]:
    if not os.path.exists(csv_path):
        return set()
    df = pd.read_csv(csv_path)
    keys = set()
    for r in df.itertuples(index=False):
        m = "" if pd.isna(r.model) else str(r.model)
        idx = "" if pd.isna(r.index) else str(r.index)
        d = "" if pd.isna(r.dim) else str(int(float(r.dim)))
        keys.add((str(r.system), m, idx, d, int(r.slice_k)))
    return keys


def evaluate_one(
    retriever: Retriever,
    chunks: pd.DataFrame,
    queries: pd.DataFrame,
    qrels: Qrels,
    system: str,
    model: str,
    index: str,
    dim: int | str,
    csv_path: str = RESULTS_CSV,
    warmup_n: int = 20,
) -> tuple[dict, dict[str, list[tuple[str, float]]]]:
    stats = retriever.build(chunks)
    chunk_to_doc = dict(zip(chunks["chunk_id"], chunks["doc_id"]))

    for text in queries["text"].iloc[:warmup_n]:
        retriever.search(str(text), top_k=TOP_K)

    latencies_ms = []
    run_for_ranx: dict[str, dict[str, float]] = {}
    run_ranked: dict[str, list[tuple[str, float]]] = {}

    for qid, text in zip(queries["query_id"], queries["text"]):
        t0 = time.perf_counter()
        hits = retriever.search(str(text), top_k=TOP_K)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)

        top_docs = maxp_aggregate(hits, chunk_to_doc, EVAL_K)
        qid_s = str(qid)
        run_ranked[qid_s] = top_docs
        run_for_ranx[qid_s] = {did: float(sc) for did, sc in top_docs}

    metrics = evaluate(qrels, Run(run_for_ranx), ["recall@10", "mrr@10", "ndcg@10"])
    p50_ms, p95_ms = [float(x) for x in np.percentile(latencies_ms, [50, 95])]
    qps = 1000.0 / float(np.mean(latencies_ms))

    row = {
        "system": system,
        "model": model,
        "index": index,
        "dim": dim,
        "slice_k": slice_of(chunks),
        "n_chunks": int(len(chunks)),
        "recall10": float(metrics["recall@10"]),
        "mrr10": float(metrics["mrr@10"]),
        "ndcg10": float(metrics["ndcg@10"]),
        "p50_ms": p50_ms,
        "p95_ms": p95_ms,
        "qps": qps,
        "build_s": float(stats["build_s"]),
        "index_mb": float(stats["index_mb"]),
        "ram_mb": float(stats["ram_mb"]),
    }
    append_result(row, csv_path=csv_path)
    return row, run_ranked


def load_model_metas(emb_dir: str = f"{DATA}/emb") -> dict[str, dict]:
    metas = {}
    for mk in MODEL_KEYS:
        p = os.path.join(emb_dir, mk, "meta.json")
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                metas[mk] = json.load(f)
    return metas


def build_run_plan(metas: dict[str, dict]) -> list[dict]:
    plan = []
    for s in SLICES:
        plan.append({"system": "tfidf", "model": "", "index": "", "dim": "", "slice_k": s})
        plan.append({"system": "bm25", "model": "", "index": "", "dim": "", "slice_k": s})
        for mk in MODEL_KEYS:
            if mk not in metas:
                continue
            full_d = int(metas[mk]["dim"])
            for idx_t in ["flat", "hnsw", "ivf"]:
                plan.append({"system": "faiss", "model": mk, "index": idx_t, "dim": full_d, "slice_k": s})
        if "qwen06" in metas:
            plan.append({
                "system": "chroma", "model": "qwen06", "index": "hnsw",
                "dim": int(metas["qwen06"]["dim"]), "slice_k": s,
            })

    for mk in MODEL_KEYS:
        if mk not in metas:
            continue
        if metas[mk].get("model_id") == "BAAI/bge-base-en-v1.5":
            continue
        full_d = int(metas[mk]["dim"])
        for d in MRL_DIMS:
            if d < full_d:
                plan.append({"system": "faiss", "model": mk, "index": "flat", "dim": d, "slice_k": 250})
    return plan


def build_encoding_csv(
    emb_dir: str = f"{DATA}/emb",
    out_csv: str = ENCODING_CSV,
) -> pd.DataFrame:
    metas = load_model_metas(emb_dir)
    rows = []
    for mk in MODEL_KEYS:
        if mk not in metas:
            continue
        meta = metas[mk]
        rows.append({
            "model": mk,
            "dim": int(meta["dim"]),
            "n_chunks": int(meta["n_chunks"]),
            "encode_seconds": float(meta["encode_seconds"]),
            "chunks_per_sec": float(meta["chunks_per_sec"]),
        })
    df = pd.DataFrame(rows, columns=ENCODING_COLS)
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    df.to_csv(out_csv, index=False)
    return df


def make_plots(
    results_csv: str = RESULTS_CSV,
    out_dir: str = RESULTS_DIR,
) -> list[str]:
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(results_csv)
    df["model"] = df["model"].fillna("")
    df["index"] = df["index"].fillna("")
    df["dim_num"] = pd.to_numeric(df["dim"], errors="coerce")

    full_dims = df[df["model"] != ""].groupby("model")["dim_num"].max().to_dict()
    is_full = df.apply(
        lambda r: (r["model"] == "") or (r["dim_num"] == full_dims.get(r["model"])),
        axis=1,
    )
    df_full = df[is_full].copy()
    saved = []

    # 1. nDCG@10 - parça sayısı
    fig, ax = plt.subplots(figsize=(8, 5))
    for sys_name in ["bm25", "tfidf"]:
        sub = df_full[df_full["system"] == sys_name].sort_values("n_chunks")
        if not sub.empty:
            ax.plot(sub["n_chunks"], sub["ndcg10"], marker="o", label=sys_name)
    for mk in MODEL_KEYS:
        sub = df_full[
            (df_full["system"] == "faiss") & (df_full["model"] == mk) & (df_full["index"] == "hnsw")
        ].sort_values("n_chunks")
        if not sub.empty:
            ax.plot(sub["n_chunks"], sub["ndcg10"], marker="o", label=f"{mk} (hnsw)")
    ax.set_xlabel("Parça sayısı (n_chunks)")
    ax.set_ylabel("nDCG@10")
    ax.set_title("nDCG@10 — Parça Sayısı")
    ax.grid(True, alpha=0.3)
    ax.legend()
    p1 = os.path.join(out_dir, "fig1_ndcg_vs_scale.png")
    fig.tight_layout(); fig.savefig(p1, dpi=150); plt.close(fig)
    saved.append(p1)

    # 2. p95 gecikme (ms, log eksen) - parça sayısı
    fig, ax = plt.subplots(figsize=(8, 5))
    for sys_name in ["bm25", "tfidf"]:
        sub = df_full[df_full["system"] == sys_name].sort_values("n_chunks")
        if not sub.empty:
            ax.plot(sub["n_chunks"], sub["p95_ms"], marker="o", label=sys_name)
    for mk in MODEL_KEYS:
        sub = df_full[
            (df_full["system"] == "faiss") & (df_full["model"] == mk) & (df_full["index"] == "hnsw")
        ].sort_values("n_chunks")
        if not sub.empty:
            ax.plot(sub["n_chunks"], sub["p95_ms"], marker="o", label=f"{mk} (hnsw)")
    ax.set_yscale("log")
    ax.set_xlabel("Parça sayısı (n_chunks)")
    ax.set_ylabel("p95 Gecikme (ms, log)")
    ax.set_title("p95 Gecikme — Parça Sayısı")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    p2 = os.path.join(out_dir, "fig2_p95_vs_scale.png")
    fig.tight_layout(); fig.savefig(p2, dpi=150); plt.close(fig)
    saved.append(p2)

    # 3. İndeks boyutu (MB) - parça sayısı
    fig, ax = plt.subplots(figsize=(8, 5))
    for sys_name in ["bm25", "tfidf"]:
        sub = df_full[df_full["system"] == sys_name].sort_values("n_chunks")
        if not sub.empty:
            ax.plot(sub["n_chunks"], sub["index_mb"], marker="o", label=sys_name)
    for idx_type in ["flat", "hnsw", "ivf"]:
        sub = df_full[
            (df_full["system"] == "faiss") & (df_full["model"] == "qwen06") & (df_full["index"] == idx_type)
        ].sort_values("n_chunks")
        if not sub.empty:
            ax.plot(sub["n_chunks"], sub["index_mb"], marker="o", label=f"faiss-{idx_type} (qwen06)")
    sub = df_full[df_full["system"] == "chroma"].sort_values("n_chunks")
    if not sub.empty:
        ax.plot(sub["n_chunks"], sub["index_mb"], marker="o", label="chroma (qwen06)")
    ax.set_xlabel("Parça sayısı (n_chunks)")
    ax.set_ylabel("İndeks Boyutu (MB)")
    ax.set_title("İndeks Boyutu (MB) — Parça Sayısı")
    ax.grid(True, alpha=0.3)
    ax.legend()
    p3 = os.path.join(out_dir, "fig3_index_mb_vs_scale.png")
    fig.tight_layout(); fig.savefig(p3, dpi=150); plt.close(fig)
    saved.append(p3)

    # 4. nDCG@10 - embedding boyutu (250K, flat)
    fig, ax = plt.subplots(figsize=(8, 5))
    sub_250_flat = df[(df["slice_k"] == 250) & (df["system"] == "faiss") & (df["index"] == "flat")]
    for mk in MODEL_KEYS:
        sub = sub_250_flat[sub_250_flat["model"] == mk].sort_values("dim_num")
        if not sub.empty:
            ax.plot(sub["dim_num"], sub["ndcg10"], marker="o", label=mk)
    ax.set_xlabel("Embedding Boyutu (dim)")
    ax.set_ylabel("nDCG@10")
    ax.set_title("nDCG@10 — Embedding Boyutu (250K, Flat)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    p4 = os.path.join(out_dir, "fig4_ndcg_vs_dim.png")
    fig.tight_layout(); fig.savefig(p4, dpi=150); plt.close(fig)
    saved.append(p4)

    # 5. 250K'da flat / hnsw / ivf / chroma: recall@10 ve p95 gecikme
    labels = ["flat", "hnsw", "ivf", "chroma"]
    recalls, p95s = [], []
    df_250 = df_full[df_full["slice_k"] == 250]
    for lbl in labels:
        if lbl == "chroma":
            row = df_250[df_250["system"] == "chroma"]
        else:
            row = df_250[(df_250["system"] == "faiss") & (df_250["model"] == "qwen06") & (df_250["index"] == lbl)]
        recalls.append(float(row["recall10"].iloc[0]) if not row.empty else 0.0)
        p95s.append(float(row["p95_ms"].iloc[0]) if not row.empty else 0.0)

    x = np.arange(len(labels))
    w = 0.35
    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax2 = ax1.twinx()
    b1 = ax1.bar(x - w / 2, recalls, w, label="Recall@10", color="tab:blue")
    b2 = ax2.bar(x + w / 2, p95s, w, label="p95 Gecikme (ms)", color="tab:orange")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Recall@10", color="tab:blue")
    ax2.set_ylabel("p95 Gecikme (ms)", color="tab:orange")
    ax1.set_ylim(0, 1.05)
    ax1.set_title("250K'da Vektör İndeks Karşılaştırması (qwen06)")
    ax1.grid(True, axis="y", alpha=0.3)
    ax1.legend([b1, b2], ["Recall@10", "p95 Gecikme (ms)"], loc="upper right")
    p5 = os.path.join(out_dir, "fig5_250k_index_compare.png")
    fig.tight_layout(); fig.savefig(p5, dpi=150); plt.close(fig)
    saved.append(p5)

    # 6. 250K'da kalite - gecikme
    fig, ax = plt.subplots(figsize=(9, 6))
    for r in df_250.itertuples(index=False):
        if r.system in ("bm25", "tfidf"):
            lbl = r.system
        elif r.system == "chroma":
            lbl = f"chroma-{r.model}"
        else:
            lbl = f"{r.model}-{r.index}"
        ax.scatter(r.p95_ms, r.ndcg10, s=55)
        ax.annotate(lbl, (r.p95_ms, r.ndcg10), textcoords="offset points", xytext=(4, 4), fontsize=8)
    ax.set_xlabel("p95 Gecikme (ms)")
    ax.set_ylabel("nDCG@10")
    ax.set_title("250K'da Kalite — Gecikme")
    ax.grid(True, alpha=0.3)
    p6 = os.path.join(out_dir, "fig6_250k_quality_vs_latency.png")
    fig.tight_layout(); fig.savefig(p6, dpi=150); plt.close(fig)
    saved.append(p6)

    return saved


def write_error_analysis(
    queries: pd.DataFrame,
    gold_map: dict[str, str],
    doc_titles: dict[str, str],
    bm25_run: dict[str, list[tuple[str, float]]],
    sem_run: dict[str, list[tuple[str, float]]],
    sem_label: str,
    out_md: str = ERRORS_MD,
    n_examples: int = 10,
) -> tuple[int, int]:
    bm25_wins, sem_wins = [], []
    for row in queries.itertuples(index=False):
        qid = str(row.query_id)
        gold_doc = gold_map.get(qid)
        if not gold_doc:
            continue
        b_docs = [d for d, _ in bm25_run.get(qid, [])[:EVAL_K]]
        s_docs = [d for d, _ in sem_run.get(qid, [])[:EVAL_K]]
        b_hit = gold_doc in b_docs
        s_hit = gold_doc in s_docs

        entry = {
            "query_id": qid,
            "text": str(row.text),
            "gold_title": doc_titles.get(gold_doc, gold_doc),
            "bm25_top3": [doc_titles.get(d, d) for d in b_docs[:3]],
            "sem_top3": [doc_titles.get(d, d) for d in s_docs[:3]],
        }
        if b_hit and not s_hit and len(bm25_wins) < n_examples:
            bm25_wins.append(entry)
        elif s_hit and not b_hit and len(sem_wins) < n_examples:
            sem_wins.append(entry)

    lines = [
        "# Hata Analizi (250K Dilimi)",
        "",
        f"Karşılaştırılan sistemler: **BM25** vs **{sem_label}**",
        "",
        f"## 1. BM25'in ilk 10'da bulduğu, {sem_label}'in bulamadığı sorgular ({len(bm25_wins)} adet)",
        "",
    ]
    for i, e in enumerate(bm25_wins, 1):
        lines += [
            f"### {i}. `{e['query_id']}` — {e['text']}",
            f"- **Doğru sayfa başlığı:** {e['gold_title']}",
            f"- **BM25 ilk 3:** {' | '.join(e['bm25_top3'])}",
            f"- **{sem_label} ilk 3:** {' | '.join(e['sem_top3'])}",
            "",
        ]

    lines += [
        f"## 2. {sem_label}'in ilk 10'da bulduğu, BM25'in bulamadığı sorgular ({len(sem_wins)} adet)",
        "",
    ]
    for i, e in enumerate(sem_wins, 1):
        lines += [
            f"### {i}. `{e['query_id']}` — {e['text']}",
            f"- **Doğru sayfa başlığı:** {e['gold_title']}",
            f"- **BM25 ilk 3:** {' | '.join(e['bm25_top3'])}",
            f"- **{sem_label} ilk 3:** {' | '.join(e['sem_top3'])}",
            "",
        ]

    os.makedirs(os.path.dirname(out_md), exist_ok=True)
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return len(bm25_wins), len(sem_wins)


def make_retriever(cfg: dict) -> Retriever:
    from s3_vector import FaissRetriever, ChromaRetriever
    from s4_lexical import TfidfRetriever, BM25Retriever

    sys_name = cfg["system"]
    if sys_name == "tfidf":
        return TfidfRetriever()
    if sys_name == "bm25":
        return BM25Retriever()
    if sys_name == "faiss":
        return FaissRetriever(cfg["model"], cfg["index"], int(cfg["dim"]))
    if sys_name == "chroma":
        return ChromaRetriever(cfg["model"])
    raise ValueError(f"Bilinmeyen sistem: {sys_name}")


def run_one_idx(run_idx: int) -> None:
    """Tek bir koşuyu temiz bir süreç içinde çalıştırır (çıkışta tüm RAM ve GPU VRAM boşalır)."""
    import gc
    import torch
    gc.collect()
    torch.cuda.empty_cache()
    os.makedirs(LOCAL_RUNS_DIR, exist_ok=True)
    metas = load_model_metas()
    plan = build_run_plan(metas)
    cfg = plan[run_idx]
    s = int(cfg["slice_k"])
    chunks = load_chunks(s)

    if cfg["model"] and int(metas[cfg["model"]]["n_chunks"]) < len(chunks):
        print(f"[{run_idx+1}/{len(plan)}] ATLANDI (embedding yok): {cfg}")
        return

    queries = load_queries()
    qrels = load_qrels()
    import sentence_transformers
    _orig_st_init = sentence_transformers.SentenceTransformer.__init__
    def _patched_st_init(self, *args, **kwargs):
        mk = kwargs.get("model_kwargs")
        if isinstance(mk, dict) and "torch_dtype" in mk and "dtype" not in mk:
            mk = dict(mk)
            mk["dtype"] = mk.pop("torch_dtype")
            kwargs["model_kwargs"] = mk
        return _orig_st_init(self, *args, **kwargs)
    sentence_transformers.SentenceTransformer.__init__ = _patched_st_init
    r = make_retriever(cfg)
    row, run_ranked = evaluate_one(
        r, chunks, queries, qrels,
        cfg["system"], cfg["model"], cfg["index"], cfg["dim"],
        csv_path=RESULTS_CSV, warmup_n=20,
    )
    print(
        f"[{run_idx+1}/{len(plan)}] TAMAM: {cfg['system']} {cfg['model']} {cfg['index']} "
        f"dim={cfg['dim']} slice={s}K -> nDCG@10={row['ndcg10']:.4f}, "
        f"Recall@10={row['recall10']:.4f}, p95={row['p95_ms']:.2f}ms, index={row['index_mb']:.1f}MB",
        flush=True,
    )
    if s == 250:
        run_tag = f"{cfg['system']}_{cfg['model']}_{cfg['index']}_{cfg['dim']}_250"
        with open(f"{LOCAL_RUNS_DIR}/{run_tag}.json", "w", encoding="utf-8") as f:
            json.dump(run_ranked, f)


def finalize_outputs() -> None:
    build_encoding_csv()
    figs = make_plots()
    print("Üretilen grafikler:", [os.path.basename(p) for p in figs])

    df = pd.read_csv(RESULTS_CSV)
    df["model"] = df["model"].fillna("")
    df["index"] = df["index"].fillna("")
    sem_250 = df[(df["slice_k"] == 250) & (df["system"].isin(["faiss", "chroma"]))]
    if sem_250.empty:
        print("UYARI: 250K semantik sonuç bulunamadı.")
        return
    best = sem_250.sort_values("ndcg10", ascending=False).iloc[0]
    best_dim = str(int(float(best["dim"])))
    best_tag = f"{best['system']}_{best['model']}_{best['index']}_{best_dim}_250"
    bm25_path = f"{LOCAL_RUNS_DIR}/bm25____250.json"
    best_path = f"{LOCAL_RUNS_DIR}/{best_tag}.json"

    if os.path.exists(bm25_path) and os.path.exists(best_path):
        with open(bm25_path, "r", encoding="utf-8") as f:
            bm25_run = json.load(f)
        with open(best_path, "r", encoding="utf-8") as f:
            best_run = json.load(f)
        queries = load_queries()
        qrels_df = pd.read_csv(f"{DATA}/qrels.tsv", sep="\t")
        gold_map = dict(zip(qrels_df["query_id"].astype(str), qrels_df["doc_id"].astype(str)))
        pages = pd.read_parquet(f"{DATA}/pages.parquet", columns=["doc_id", "title"])
        doc_titles = dict(zip(pages["doc_id"].astype(str), pages["title"].astype(str)))
        sem_label = f"{best['system']}-{best['model']}-{best['index']}-{best_dim}"
        n_b, n_s = write_error_analysis(queries, gold_map, doc_titles, bm25_run, best_run, sem_label)
        print(f"errors.md yazıldı: BM25={n_b}, {sem_label}={n_s}")
    else:
        print(f"UYARI: 250K run dosyaları eksik: bm25={os.path.exists(bm25_path)}, best={os.path.exists(best_path)}")


def run_full() -> None:
    """72 koşunun her birini ayrı alt süreçte çalıştırır; tamamlananları atlar."""
    metas = load_model_metas()
    plan = build_run_plan(metas)
    done = completed_keys(RESULTS_CSV)
    print(f"Toplam planlanan koşu: {len(plan)}, önceden tamamlanan: {len(done)}", flush=True)

    env = os.environ.copy()
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    for i, cfg in enumerate(plan):
        key = (cfg["system"], cfg["model"], cfg["index"], str(cfg["dim"]), int(cfg["slice_k"]))
        import gc
        import torch
        gc.collect()
        torch.cuda.empty_cache()
        if key in done:
            print(f"[{i+1}/{len(plan)}] ATLANDI (zaten var): {key}", flush=True)
            continue
        print(f"[{i+1}/{len(plan)}] Başlıyor (temiz süreç): {key}", flush=True)
        subprocess.run(
            [sys.executable, os.path.abspath(__file__), "--mode", "one", "--run-idx", str(i)],
            env=env,
            check=True,
        )

    finalize_outputs()


def run_smoke() -> None:
    metas = load_model_metas()
    qwen_dim = int(metas["qwen06"]["dim"])
    queries = load_queries()
    qrels = load_qrels()
    chunks = load_chunks(20)
    smoke_csv = "/tmp/smoke_results.csv"
    if os.path.exists(smoke_csv):
        os.remove(smoke_csv)
    for cfg in [
        {"system": "bm25", "model": "", "index": "", "dim": "", "slice_k": 20},
        {"system": "faiss", "model": "qwen06", "index": "flat", "dim": qwen_dim, "slice_k": 20},
    ]:
        r = make_retriever(cfg)
        row, _ = evaluate_one(
            r, chunks, queries, qrels,
            cfg["system"], cfg["model"], cfg["index"], cfg["dim"],
            csv_path=smoke_csv, warmup_n=20,
        )
        print("SMOKE OK:", row["system"], row["model"], row["index"],
              f"nDCG@10={row['ndcg10']:.4f}", f"p95={row['p95_ms']:.2f}ms")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["smoke", "full", "one", "finalize"], default="full")
    ap.add_argument("--run-idx", type=int, default=0)
    args = ap.parse_args()
    if args.mode == "smoke":
        run_smoke()
    elif args.mode == "one":
        run_one_idx(args.run_idx)
    elif args.mode == "finalize":
        finalize_outputs()
    elif args.mode == "full":
        run_full()
