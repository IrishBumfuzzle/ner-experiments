"""On-disk cache of ProductRecords (metadata + 768-d embeddings) keyed by ASIN.

Streaming ``products.csv`` (722 MB, JSON-string embeddings) takes minutes, and
every simulation seed / sampler arm needs the same records. One pass writes

    <path>.npz    asins (N,), embeddings (N, 768) float32
    <path>.jsonl  one metadata row per ASIN, same order

and ``load_record_cache`` rebuilds ``ProductRecord`` objects in a second.
"""

import json
import logging
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Union

import numpy as np

from ecommerce_ner.data_loader import AmazonProductsLoader, ProductRecord

logger = logging.getLogger(__name__)

_META_FIELDS = ("parent_asin", "title", "brand", "price", "average_rating", "rating_number",
                "main_category", "categories", "features_text", "description_text")


def _paths(path: Union[str, Path]):
    base = Path(path)
    base = base.with_suffix("") if base.suffix in (".npz", ".jsonl") else base
    return base.with_suffix(".npz"), base.with_suffix(".jsonl")


def build_record_cache(
    csv_path: Union[str, Path],
    out_path: Union[str, Path],
    asins: Optional[Iterable[str]] = None,
    limit: Optional[int] = None,
    embedding_dim: int = 768,
) -> int:
    """Stream the CSV once and cache the selected records (all of them if ``asins`` is None).

    Records without a valid embedding get a zero vector (and ``has_embedding``
    False in the metadata) so indices stay aligned. Returns the record count.
    """
    wanted: Optional[Set[str]] = set(asins) if asins is not None else None
    npz_path, meta_path = _paths(out_path)
    npz_path.parent.mkdir(parents=True, exist_ok=True)

    ids: List[str] = []
    embs: List[np.ndarray] = []
    seen: Set[str] = set()
    with open(meta_path, "w", encoding="utf-8") as meta:
        for rec in AmazonProductsLoader(csv_path).stream_records(load_embeddings=True, limit=limit):
            if rec.parent_asin in seen or (wanted is not None and rec.parent_asin not in wanted):
                continue
            seen.add(rec.parent_asin)
            ok = rec.embedding is not None and len(rec.embedding) == embedding_dim
            row = {k: getattr(rec, k) for k in _META_FIELDS}
            row["has_embedding"] = bool(ok)
            meta.write(json.dumps(row, ensure_ascii=False) + "\n")
            ids.append(rec.parent_asin)
            embs.append(rec.embedding.astype(np.float32) if ok else np.zeros(embedding_dim, np.float32))
            if wanted is not None and len(seen) == len(wanted):
                break

    matrix = np.stack(embs) if embs else np.zeros((0, embedding_dim), np.float32)
    np.savez(npz_path, asins=np.array(ids), embeddings=matrix)
    if wanted is not None and len(seen) < len(wanted):
        logger.warning(f"record cache: {len(wanted) - len(seen)} requested ASINs not found in {csv_path}")
    logger.info(f"Cached {len(ids)} records to {npz_path} / {meta_path}")
    return len(ids)


def load_record_cache(path: Union[str, Path]) -> Dict[str, ProductRecord]:
    """Load a cache written by ``build_record_cache`` as ``{asin: ProductRecord}``."""
    npz_path, meta_path = _paths(path)
    data = np.load(npz_path, allow_pickle=False)
    matrix = data["embeddings"]
    out: Dict[str, ProductRecord] = {}
    with open(meta_path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            row = json.loads(line)
            has_emb = row.pop("has_embedding", True)
            out[row["parent_asin"]] = ProductRecord(**row, embedding=matrix[i] if has_emb else None)
    return out


def record_cache_exists(path: Union[str, Path]) -> bool:
    npz_path, meta_path = _paths(path)
    return npz_path.exists() and meta_path.exists()
