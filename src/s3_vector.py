import torch
import gc
import json
import math
import os
import shutil
import time

import chromadb
import faiss
import numpy as np
import pandas as pd

from common import DATA, TOP_K, Retriever, index_dir, load_queries, path_mb, rss_mb, slice_of
from s2_embed import Encoder, load_embeddings


class FaissRetriever(Retriever):
    """FAISS (flat, hnsw, ivf) tabanlı vektör arama motoru."""

    def __init__(self, model_key: str, index_type: str, dim: int | None = None):
        if index_type not in ("flat", "hnsw", "ivf"):
            raise ValueError(f"Geçersiz index_type: {index_type}")
        self.model_key = model_key
        self.index_type = index_type
        if dim is None:
            with open(f"{DATA}/emb/{model_key}/meta.json", encoding="utf-8") as f:
                dim = json.load(f)["dim"]
        self.dim = int(dim)
        self.name = f"faiss-{model_key}-{index_type}-{self.dim}"
        self.index = None
        self.chunk_ids: list[str] = []
        self.encoder: Encoder | None = None

    def build(self, chunks: pd.DataFrame) -> dict:
        """FAISS indeksini kurar, diske kaydeder ve kurulum istatistiklerini döner."""
        self.chunk_ids = chunks["chunk_id"].tolist()

        ram0 = rss_mb()
        t0 = time.perf_counter()

        vecs = np.ascontiguousarray(
            load_embeddings(self.model_key, self.dim, self.chunk_ids),
            dtype=np.float32,
        )
        n, d = vecs.shape

        if self.index_type == "flat":
            index = faiss.IndexFlatIP(d)
            index.add(vecs)
        elif self.index_type == "hnsw":
            index = faiss.IndexHNSWFlat(d, 32, faiss.METRIC_INNER_PRODUCT)
            index.hnsw.efConstruction = 200
            index.add(vecs)
            index.hnsw.efSearch = 128
        elif self.index_type == "ivf":
            nlist = max(1, min(int(4 * math.sqrt(n)), n))
            quantizer = faiss.IndexFlatIP(d)
            index = faiss.IndexIVFFlat(quantizer, d, nlist, faiss.METRIC_INNER_PRODUCT)
            index.train(vecs)
            index.add(vecs)
            index.nprobe = 16

        del vecs
        gc.collect()

        out_dir = index_dir(self.name, chunks)
        faiss.write_index(index, os.path.join(out_dir, "index.faiss"))
        faiss.omp_set_num_threads(1)

        build_s = time.perf_counter() - t0
        ram_mb = rss_mb() - ram0
        index_mb = path_mb(out_dir)

        self.index = index
        if self.encoder is None:
            self.encoder = Encoder(self.model_key, self.dim)

        return {
            "build_s": float(build_s),
            "index_mb": float(index_mb),
            "ram_mb": float(ram_mb),
        }

    def search(self, query: str, top_k: int = TOP_K) -> list[tuple[str, float]]:
        """Sorguyu kodlar ve skor azalan sırada en fazla top_k (chunk_id, score) döner."""
        if self.index is None or self.encoder is None:
            raise RuntimeError("Arama öncesi build() çağrılmalıdır.")
        q = np.ascontiguousarray(self.encoder.encode_queries([query]), dtype=np.float32)
        k = min(top_k, len(self.chunk_ids))
        scores, idx = self.index.search(q, k)
        return [
            (self.chunk_ids[int(i)], float(s))
            for i, s in zip(idx[0], scores[0])
            if int(i) >= 0
        ]


class ChromaRetriever(Retriever):
    """ChromaDB (HNSW, inner product) tabanlı vektör veritabanı arama motoru."""

    def __init__(self, model_key: str):
        self.model_key = model_key
        self.name = f"chroma-{model_key}"
        self.client = None
        self.collection = None
        self.n_items = 0
        self.encoder: Encoder | None = None

    def build(self, chunks: pd.DataFrame) -> dict:
        """Yerel diskte Chroma koleksiyonunu kurar, Drive'a kopyalar ve istatistikleri döner."""
        chunk_ids = chunks["chunk_id"].tolist()
        doc_ids = chunks["doc_id"].tolist()
        self.n_items = len(chunk_ids)

        local_dir = f"/content/chroma/{self.name}_{slice_of(chunks)}"
        if os.path.exists(local_dir):
            shutil.rmtree(local_dir)
        os.makedirs(local_dir, exist_ok=True)

        ram0 = rss_mb()
        t0 = time.perf_counter()

        vecs = np.ascontiguousarray(
            load_embeddings(self.model_key, None, chunk_ids),
            dtype=np.float32,
        )

        client = chromadb.PersistentClient(path=local_dir)
        collection = client.create_collection(
            name="chunks",
            metadata={"hnsw:space": "ip"},
        )

        batch_size = 5000
        for i in range(0, len(chunk_ids), batch_size):
            j = i + batch_size
            collection.add(
                ids=chunk_ids[i:j],
                embeddings=vecs[i:j].tolist(),
                metadatas=[{"doc_id": d} for d in doc_ids[i:j]],
            )

        del vecs
        gc.collect()

        build_s = time.perf_counter() - t0
        ram_mb = rss_mb() - ram0
        index_mb = path_mb(local_dir)

        out_dir = index_dir(self.name, chunks)
        shutil.rmtree(out_dir, ignore_errors=True)
        os.makedirs(out_dir, exist_ok=True)
        shutil.copytree(local_dir, out_dir, dirs_exist_ok=True)

        self.client = client
        self.collection = collection
        if self.encoder is None:
            self.encoder = Encoder(self.model_key, None)

        return {
            "build_s": float(build_s),
            "index_mb": float(index_mb),
            "ram_mb": float(ram_mb),
        }

    def search(self, query: str, top_k: int = TOP_K) -> list[tuple[str, float]]:
        """Sorguyu kodlar ve Chroma koleksiyonunda en fazla top_k (chunk_id, score) döner."""
        if self.collection is None or self.encoder is None:
            raise RuntimeError("Arama öncesi build() çağrılmalıdır.")
        q = self.encoder.encode_queries([query])[0].tolist()
        n_res = min(top_k, self.n_items)
        res = self.collection.query(query_embeddings=[q], n_results=n_res)
        pairs = [
            (cid, float(1.0 - dist))
            for cid, dist in zip(res["ids"][0], res["distances"][0])
        ]
        pairs.sort(key=lambda x: x[1], reverse=True)
        return pairs[:top_k]


if __name__ == "__main__":
    sample = pd.read_parquet(f"{DATA}/sample_chunks.parquet")
    queries = load_queries().head(3)

    retrievers = [
        FaissRetriever("qwen06", "flat", 1024),
        FaissRetriever("qwen06", "hnsw", 1024),
        FaissRetriever("qwen06", "ivf", 1024),
        ChromaRetriever("qwen06"),
    ]

    for r in retrievers:
        stats = r.build(sample)
        print(f"\n=== {r.name} | { {k: round(v, 4) for k, v in stats.items()} } ===")
        for row in queries.itertuples():
            top5 = r.search(row.text, top_k=TOP_K)[:5]
            print(f"  {row.query_id}: {[(cid, round(sc, 4)) for cid, sc in top5]}")
        r.encoder = None
        del r
        gc.collect()
