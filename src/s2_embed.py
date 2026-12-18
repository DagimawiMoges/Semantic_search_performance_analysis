# Öğrenci 2 — Embedding üretimi ve boyut çalışması (Proje 13)
import os
import sys
import json
import time
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from common import DATA, load_chunks, load_queries

# Resmi model tanımları ve yüklenmezse kullanılacak yedekler
MODELS = {
    "qwen06": {"hf_id": "Qwen/Qwen3-Embedding-0.6B", "fallback": None,                        "batch_size": 64},
    "gemma":  {"hf_id": "google/embeddinggemma-2",   "fallback": "google/embeddinggemma-300m", "batch_size": 64},
    "voyage": {"hf_id": "MongoDB/voyage-4-nano",     "fallback": "BAAI/bge-base-en-v1.5",      "batch_size": 64},
    "qwen4b": {"hf_id": "Qwen/Qwen3-Embedding-4B",   "fallback": None,                        "batch_size": 16},
}

# chunk_id -> satır indeksi eşlemesi (hızlı erişim için bellekte önbelleklenir)
_CHUNK_ID_TO_IDX: dict[str, int] | None = None


def _get_chunk_id_map() -> dict[str, int]:
    """chunks.parquet içindeki chunk_id sırasını sözlük olarak döndürür."""
    global _CHUNK_ID_TO_IDX
    if _CHUNK_ID_TO_IDX is None:
        ids = pd.read_parquet(f"{DATA}/chunks.parquet", columns=["chunk_id"])["chunk_id"].tolist()
        _CHUNK_ID_TO_IDX = {cid: i for i, cid in enumerate(ids)}
    return _CHUNK_ID_TO_IDX


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Vektörleri L2 normuna göre birim uzunluğa (1.0) getirir."""
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return vectors / norms


class Encoder:
    """Sorgu ve belge kodlama sınıfı (Öğrenci 3 ve 5 tarafından kullanılır)."""

    def __init__(self, model_key: str, dim: int | None = None):
        if model_key not in MODELS:
            raise ValueError(f"Geçersiz model_key: {model_key}. Seçenekler: {list(MODELS.keys())}")
        self.model_key = model_key
        self.dim = dim
        self.cfg = MODELS[model_key]
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        model_kwargs = {"torch_dtype": torch.float16} if self.device == "cuda" else {}

        # Ana modeli yüklemeyi dene, hata verirse yedek modele geç
        try:
            self.actual_model_id = self.cfg["hf_id"]
            self.model = SentenceTransformer(
                self.actual_model_id,
                device=self.device,
                trust_remote_code=True,
                model_kwargs=model_kwargs,
            )
        except Exception as e:
            if self.cfg["fallback"] is None:
                raise e
            print(f"Uyarı: {self.cfg['hf_id']} yüklenemedi ({e}). Yedek modele geçiliyor: {self.cfg['fallback']}")
            self.actual_model_id = self.cfg["fallback"]
            self.model = SentenceTransformer(
                self.actual_model_id,
                device=self.device,
                trust_remote_code=True,
                model_kwargs=model_kwargs,
            )

        self.model.max_seq_length = 512

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        """float32, (n, dim), L2-normalize. dim verilirse ilk dim sütun + yeniden normalize."""
        bs = self.cfg["batch_size"]
        if hasattr(self.model, "encode_query"):
            emb = self.model.encode_query(
                texts,
                batch_size=bs,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
        else:
            emb = self.model.encode(
                texts,
                batch_size=bs,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
        emb = np.asarray(emb, dtype=np.float32)
        if emb.ndim == 1:
            emb = emb[None, :]
        if self.dim is not None:
            emb = _l2_normalize(emb[:, :self.dim])
        return np.ascontiguousarray(emb, dtype=np.float32)

    def encode_documents(self, texts: list[str], batch_size: int | None = None) -> np.ndarray:
        """Belge parçalarını kodlar, L2-normalize eder ve float16 döner."""
        bs = batch_size or self.cfg["batch_size"]
        if hasattr(self.model, "encode_document"):
            emb = self.model.encode_document(
                texts,
                batch_size=bs,
                normalize_embeddings=True,
                show_progress_bar=True,
                convert_to_numpy=True,
            )
        else:
            emb = self.model.encode(
                texts,
                batch_size=bs,
                normalize_embeddings=True,
                show_progress_bar=True,
                convert_to_numpy=True,
            )
        return np.asarray(emb, dtype=np.float16)


def load_embeddings(model_key: str, dim: int | None, chunk_ids: list[str]) -> np.ndarray:
    """chunks.npy'den verilen chunk_id'lerin satırlarını float32 olarak döner;
    dim verilirse [:, :dim] kesip yeniden L2-normalize eder."""
    id_map = _get_chunk_id_map()
    indices = [id_map[cid] for cid in chunk_ids]

    emb_path = f"{DATA}/emb/{model_key}/chunks.npy"
    arr = np.load(emb_path, mmap_mode="r")
    emb = np.array(arr[indices], dtype=np.float32)

    if dim is not None:
        emb = _l2_normalize(emb[:, :dim])

    return np.ascontiguousarray(emb, dtype=np.float32)


def encode_and_save(model_key: str, slice_k: int | None = None) -> dict:
    """Belirtilen model için tüm parçaları ve 500 sorguyu kodlayıp emb/<model_key>/ altına kaydeder."""
    chunks_df = load_chunks(slice_k) if slice_k is not None else pd.read_parquet(f"{DATA}/chunks.parquet")
    queries_df = load_queries()

    out_dir = f"{DATA}/emb/{model_key}"
    os.makedirs(out_dir, exist_ok=True)

    enc = Encoder(model_key)

    # Parçaları kodla ve süreyi ölç
    t0 = time.perf_counter()
    doc_emb = enc.encode_documents(chunks_df["content"].tolist())
    encode_seconds = time.perf_counter() - t0

    # 500 sorguyu kodla ve float16 olarak sakla
    qry_emb = enc.encode_queries(queries_df["text"].tolist()).astype(np.float16)

    np.save(f"{out_dir}/chunks.npy", doc_emb)
    np.save(f"{out_dir}/queries.npy", qry_emb)

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    meta = {
        "model_id": enc.actual_model_id,
        "dim": int(doc_emb.shape[1]),
        "n_chunks": int(doc_emb.shape[0]),
        "encode_seconds": round(encode_seconds, 2),
        "chunks_per_sec": round(doc_emb.shape[0] / max(encode_seconds, 1e-6), 2),
        "gpu": gpu_name,
    }
    with open(f"{out_dir}/meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    del enc
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return meta


if __name__ == "__main__":
    # Doğrudan çalıştırıldığında eksik modelleri sırayla üretir
    targets = sys.argv[1:] if len(sys.argv) > 1 else ["qwen06", "gemma", "voyage", "qwen4b"]
    for mk in targets:
        if os.path.exists(f"{DATA}/emb/{mk}/meta.json"):
            print(f"{mk} zaten hazır, atlanıyor.")
            continue
        print(f"\n>>> {mk} kodlanıyor...")
        print("Tamamlandı:", encode_and_save(mk))
