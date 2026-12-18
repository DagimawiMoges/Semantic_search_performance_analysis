# Öğrenci 4 — Klasik arama (TF-IDF ve BM25) — Proje 13
import os, re, time
import numpy as np
import pandas as pd
import joblib
import scipy.sparse as sp
import Stemmer
import bm25s
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from common import DATA, TOP_K, Retriever, index_dir, path_mb, rss_mb

# Tokenizer (iki motor için aynı, sorgular için de aynı)
_stem = Stemmer.Stemmer("english")

def tokenize(text: str) -> list[str]:
    toks = re.findall(r"[a-z0-9]+", text.lower())
    return _stem.stemWords([t for t in toks if t not in ENGLISH_STOP_WORDS])


class TfidfRetriever(Retriever):
    name = "tfidf"

    def __init__(self):
        self.vec = None
        self.X = None
        self.ids = None

    def build(self, chunks: pd.DataFrame) -> dict:
        ram0 = rss_mb()
        t0 = time.perf_counter()
        self.vec = TfidfVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None,
                                   sublinear_tf=True, norm="l2", dtype=np.float32)
        self.X = self.vec.fit_transform(chunks["content"].tolist()).tocsr()
        self.ids = chunks["chunk_id"].to_numpy()
        d = index_dir(self.name, chunks)
        sp.save_npz(f"{d}/X.npz", self.X)
        joblib.dump(self.vec, f"{d}/vectorizer.joblib")
        build_s = time.perf_counter() - t0
        return {"build_s": build_s, "index_mb": path_mb(d), "ram_mb": rss_mb() - ram0}

    def search(self, query: str, top_k: int = TOP_K) -> list[tuple[str, float]]:
        q = self.vec.transform([query])
        scores = (self.X @ q.T).toarray().ravel()
        k = min(top_k, scores.shape[0])
        if k == 0:
            return []
        idx = np.argpartition(-scores, k - 1)[:k]
        idx = idx[np.argsort(-scores[idx])]
        return [(str(self.ids[i]), float(scores[i])) for i in idx]


class BM25Retriever(Retriever):
    name = "bm25"

    def __init__(self):
        self.retriever = None
        self.ids = None

    def build(self, chunks: pd.DataFrame) -> dict:
        ram0 = rss_mb()
        t0 = time.perf_counter()
        self.retriever = bm25s.BM25(k1=1.5, b=0.75)
        self.retriever.index([tokenize(c) for c in chunks["content"]], show_progress=False)
        self.ids = chunks["chunk_id"].to_numpy()
        d = index_dir(self.name, chunks)
        self.retriever.save(d)
        build_s = time.perf_counter() - t0
        return {"build_s": build_s, "index_mb": path_mb(d), "ram_mb": rss_mb() - ram0}

    def search(self, query: str, top_k: int = TOP_K) -> list[tuple[str, float]]:
        k = min(top_k, len(self.ids))
        docs, scores = self.retriever.retrieve([tokenize(query)], k=k,
                                               show_progress=False, n_threads=0)
        return [(str(self.ids[int(i)]), float(s)) for i, s in zip(docs[0], scores[0])]


if __name__ == "__main__":
    # Doğrudan çalıştırılınca: sample_chunks üzerinde tüm retriever'ları kur,
    # queries.jsonl'den 3 sorgu çalıştır, ilk 5 sonucun chunk_id ve skorunu yazdır.
    chunks = pd.read_parquet(f"{DATA}/sample_chunks.parquet")
    queries = pd.read_json(f"{DATA}/queries.jsonl", lines=True).head(3)
    for r in [TfidfRetriever(), BM25Retriever()]:
        stats = r.build(chunks)
        print(f"=== {r.name} | {len(chunks)} parça | "
              + ", ".join(f"{k}={v:.3f}" for k, v in stats.items()))
        for qid, text in zip(queries.query_id, queries.text):
            print(f"  {qid}: {text}")
            for cid, sc in r.search(text)[:5]:
                print(f"     {cid}  {sc:.4f}")
        print()
