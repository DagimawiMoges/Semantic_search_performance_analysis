import json
import os
import random
import re
from statistics import median
import pandas as pd
from bs4 import BeautifulSoup
from datasets import load_dataset

DATA_DIR = "/content/drive/MyDrive/BVA/data"
SEED = 42
SLICES = [20, 50, 100, 250]
CUT_HEADINGS = {"References", "See also", "External links", "Notes", "Further reading"}


def stream_split(split: str):
    return load_dataset(
        "google-research-datasets/natural_questions",
        split=split,
        streaming=True,
    )


def clean_html(html: str) -> str | None:
    soup = BeautifulSoup(html, "lxml")

    for tag in soup.select(
        "script, style, table, sup, .navbox, .reference, .reflist, .mw-editsection"
    ):
        tag.decompose()

    parts = []
    for tag in soup.find_all(["p", "li", "h2", "h3"]):
        txt = re.sub(r"\s+", " ", tag.get_text(" ", strip=True)).strip()
        if not txt:
            continue
        if tag.name == "h2" and txt in CUT_HEADINGS:
            break
        parts.append(txt)

    text = "\n".join(parts)
    if len(text.split()) < 100:
        return None
    return text


def chunk_page(doc_id: str, title: str, text: str) -> list[dict]:
    w = text.split()
    chunks = []
    for s in range(0, max(len(w) - 40, 1), 160):
        piece = w[s : s + 200]
        if len(chunks) > 0 and len(piece) < 50:
            continue
        chunk_idx = len(chunks)
        chunks.append({
            "chunk_id": f"{doc_id}_c{chunk_idx:03d}",
            "doc_id": doc_id,
            "content": title + "\n" + " ".join(piece),
            "n_words": len(piece),
        })
    return chunks


def is_answered_p(row) -> bool:
    tokens = row["document"]["tokens"]["token"]
    for la in row["annotations"]["long_answer"]:
        st = la["start_token"]
        if st != -1 and 0 <= st < len(tokens) and tokens[st] == "<P>":
            return True
    return False


def process_validation():
    raw_pages = {}
    answered_candidates = []

    for i, row in enumerate(stream_split("validation"), 1):
        title = row["document"]["title"]
        if title not in raw_pages:
            text = clean_html(row["document"]["html"])
            raw_pages[title] = (row["document"]["url"], text)

        if is_answered_p(row):
            answered_candidates.append((row["question"]["text"], title))

        if i % 2000 == 0:
            print(f"  validation işlenen satır: {i}/7830", flush=True)

    val_pages = []
    title_to_doc_id = {}
    page_chunks = {}

    for title in sorted(raw_pages.keys()):
        url, text = raw_pages[title]
        if text is None:
            continue
        doc_id = f"d{len(val_pages):06d}"
        title_to_doc_id[title] = doc_id
        val_pages.append({
            "doc_id": doc_id,
            "title": title,
            "url": url,
            "text": text,
            "source": "val",
        })
        page_chunks[doc_id] = chunk_page(doc_id, title, text)

    valid_candidates = [
        (q_text, title_to_doc_id[title])
        for q_text, title in answered_candidates
        if title in title_to_doc_id
    ]

    rng = random.Random(SEED)
    rng.shuffle(valid_candidates)

    gold_doc_ids = set()
    gold_total_chunks = 0
    queries = []
    qrels = []

    for q_text, doc_id in valid_candidates:
        added = 0 if doc_id in gold_doc_ids else len(page_chunks[doc_id])
        if gold_total_chunks + added > 15_000:
            continue
        gold_doc_ids.add(doc_id)
        gold_total_chunks += added
        qid = f"q{len(queries):04d}"
        queries.append({"query_id": qid, "text": q_text})
        qrels.append({"query_id": qid, "doc_id": doc_id, "score": 1})
        if len(queries) == 500:
            break

    return val_pages, page_chunks, queries, qrels, gold_doc_ids, gold_total_chunks, set(raw_pages.keys())


def collect_train_pages(
    seen_titles: set[str],
    start_doc_idx: int,
    current_total_chunks: int,
    target_total_chunks: int = 255_000,
):
    train_pages = []
    train_chunks = {}
    next_idx = start_doc_idx
    total_chunks = current_total_chunks

    for row in stream_split("train"):
        if total_chunks >= target_total_chunks:
            break
        title = row["document"]["title"]
        if title in seen_titles:
            continue
        seen_titles.add(title)

        text = clean_html(row["document"]["html"])
        if text is None:
            continue

        doc_id = f"d{next_idx:06d}"
        next_idx += 1
        chunks = chunk_page(doc_id, title, text)
        train_pages.append({
            "doc_id": doc_id,
            "title": title,
            "url": row["document"]["url"],
            "text": text,
            "source": "train",
        })
        train_chunks[doc_id] = chunks
        total_chunks += len(chunks)

        if len(train_pages) % 1000 == 0:
            print(
                f"  train toplanan sayfa: {len(train_pages)} | toplam parça: {total_chunks}/{target_total_chunks}",
                flush=True,
            )

    return train_pages, train_chunks


def assign_slices(val_pages, train_pages, all_page_chunks, gold_doc_ids):
    gold_pages = [p for p in val_pages if p["doc_id"] in gold_doc_ids]
    other_val_pages = [p for p in val_pages if p["doc_id"] not in gold_doc_ids]
    random.Random(SEED).shuffle(other_val_pages)

    ordered_pages = gold_pages + other_val_pages + train_pages

    kept_pages = []
    kept_chunks = []
    cum = 0

    for page in ordered_pages:
        doc_chunks = all_page_chunks[page["doc_id"]]
        n = len(doc_chunks)
        assigned_s = None
        for s in SLICES:
            if cum + n <= s * 1000:
                assigned_s = s
                break
        if assigned_s is None:
            break

        cum += n
        kept_pages.append(page)
        for c in doc_chunks:
            kept_chunks.append({
                "chunk_id": c["chunk_id"],
                "doc_id": c["doc_id"],
                "content": c["content"],
                "n_words": c["n_words"],
                "slice_k": assigned_s,
            })

    return kept_pages, kept_chunks


def main():
    os.makedirs(DATA_DIR, exist_ok=True)

    print("1/4 Validation işleniyor...", flush=True)
    val_pages, val_chunks, queries, qrels, gold_doc_ids, gold_total_chunks, seen_titles = process_validation()
    val_total_chunks = sum(len(v) for v in val_chunks.values())
    print(f"Validation tamam: {len(val_pages)} sayfa, {val_total_chunks} parça, {len(queries)} soru.", flush=True)

    print("2/4 Train ek sayfaları toplanıyor (hedef: 255.000 toplam parça)...", flush=True)
    train_pages, train_chunks = collect_train_pages(
        seen_titles=seen_titles,
        start_doc_idx=len(val_pages),
        current_total_chunks=val_total_chunks,
        target_total_chunks=255_000,
    )

    all_page_chunks = {**val_chunks, **train_chunks}

    print("3/4 Dilimler atanıyor...", flush=True)
    kept_pages, kept_chunks = assign_slices(val_pages, train_pages, all_page_chunks, gold_doc_ids)

    pages_df = pd.DataFrame(kept_pages, columns=["doc_id", "title", "url", "text", "source"])
    pages_df = pages_df.sort_values("doc_id").reset_index(drop=True)

    chunks_df = pd.DataFrame(kept_chunks, columns=["chunk_id", "doc_id", "content", "n_words", "slice_k"])
    chunks_df = chunks_df.sort_values("chunk_id").reset_index(drop=True)

    sample_chunks_df = (
        chunks_df[chunks_df["slice_k"] == 20]
        .sample(n=1000, random_state=SEED)
        .sort_values("chunk_id")
        .reset_index(drop=True)
    )

    qrels_df = pd.DataFrame(qrels, columns=["query_id", "doc_id", "score"])

    print("4/4 Beş dosya Drive'a yazılıyor...", flush=True)
    pages_df.to_parquet(f"{DATA_DIR}/pages.parquet", index=False)
    chunks_df.to_parquet(f"{DATA_DIR}/chunks.parquet", index=False)
    sample_chunks_df.to_parquet(f"{DATA_DIR}/sample_chunks.parquet", index=False)

    with open(f"{DATA_DIR}/queries.jsonl", "w", encoding="utf-8") as f:
        for q in queries:
            f.write(json.dumps(q, ensure_ascii=False) + "\n")

    qrels_df.to_csv(f"{DATA_DIR}/qrels.tsv", sep="\t", index=False)

    # Konsol özeti
    n_val = int((pages_df["source"] == "val").sum())
    n_train = int((pages_df["source"] == "train").sum())
    print("\n=== ÖZET ===")
    print(f"Sayfa sayısı (val / train / toplam): {n_val} / {n_train} / {len(pages_df)}")
    print("Dilim başına parça sayısı (kümülatif):")
    for s in SLICES:
        cnt = int((chunks_df["slice_k"] <= s).sum())
        diff_pct = (s * 1000 - cnt) / (s * 1000) * 100
        print(f"  {s}K dilimi: {cnt} parça (hedefin %{diff_pct:.2f} altında)")
    print(f"sample_chunks.parquet satır sayısı: {len(sample_chunks_df)}")
    print(f"Soru sayısı: {len(queries)}")
    print(f"Gold parça sayısı: {gold_total_chunks}")
    print(f"Parça başına medyan kelime sayısı: {median(chunks_df['n_words'].tolist())}")


if __name__ == "__main__":
    main()
