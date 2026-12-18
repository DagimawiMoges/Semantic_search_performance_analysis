import os, psutil, pandas as pd

DATA = "/content/drive/MyDrive/BVA/data"
SEED = 42
SLICES = [20, 50, 100, 250]   # bin parça
TOP_K = 100                   # motorun döndürdüğü parça sayısı
EVAL_K = 10                   # puanlanan sayfa sayısı

def load_chunks(slice_k: int) -> pd.DataFrame:
    df = pd.read_parquet(f"{DATA}/chunks.parquet")
    return df[df.slice_k <= slice_k].reset_index(drop=True)

def load_queries() -> pd.DataFrame:
    return pd.read_json(f"{DATA}/queries.jsonl", lines=True)

def slice_of(chunks: pd.DataFrame) -> int:
    return int(chunks.slice_k.max())

def index_dir(name: str, chunks: pd.DataFrame) -> str:
    d = f"{DATA}/indexes/{name}_{slice_of(chunks)}"
    os.makedirs(d, exist_ok=True)
    return d

def rss_mb() -> float:
    return psutil.Process().memory_info().rss / 2**20

def path_mb(path: str) -> float:
    if os.path.isfile(path):
        return os.path.getsize(path) / 2**20
    return sum(os.path.getsize(os.path.join(r, f))
               for r, _, fs in os.walk(path) for f in fs) / 2**20

class Retriever:
    name: str  # ör. "bm25", "tfidf", "faiss-qwen06-hnsw-1024", "chroma-qwen06"

    def build(self, chunks: pd.DataFrame) -> dict:
        """İndeksi kurar ve diske kaydeder.
        Döner: {"build_s": float, "index_mb": float, "ram_mb": float}"""
        raise NotImplementedError

    def search(self, query: str, top_k: int = TOP_K) -> list[tuple[str, float]]:
        """Tek sorgu, ham metin. Döner: [(chunk_id, score), ...] skor azalan,
        en fazla top_k eleman. Semantik motorlarda sorgu kodlama bu çağrının içindedir."""
        raise NotImplementedError
