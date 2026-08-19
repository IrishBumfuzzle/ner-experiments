"""Data loader and streaming utilities for Amazon products dataset with 768d embeddings."""

import ast
import csv
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Generator, Iterator, List, Optional, Union

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class ProductRecord:
    """Represents a single Amazon product record."""
    parent_asin: str
    title: str
    brand: str
    price: Optional[float] = None
    average_rating: Optional[float] = None
    rating_number: Optional[int] = None
    main_category: str = ""
    categories: List[str] = None  # type: ignore
    features_text: str = ""
    description_text: str = ""
    embedding: Optional[np.ndarray] = None

    def __post_init__(self):
        if self.categories is None:
            self.categories = []

    @property
    def full_text(self) -> str:
        """Construct full textual representation for NER or semantic indexing."""
        parts = [self.title]
        if self.features_text and self.features_text != "\\N":
            parts.append(self.features_text)
        if self.description_text and self.description_text != "\\N":
            parts.append(self.description_text)
        return " | ".join(p.strip() for p in parts if p.strip())


def parse_float(val: Any) -> Optional[float]:
    """Safely parse float value."""
    if val is None or val == "" or val == "\\N":
        return None
    try:
        return float(val)
    except (ValueError, TypeError):
        return None


def parse_int(val: Any) -> Optional[int]:
    """Safely parse int value."""
    if val is None or val == "" or val == "\\N":
        return None
    try:
        return int(float(val))
    except (ValueError, TypeError):
        return None


def parse_categories(val: Any) -> List[str]:
    """Safely parse category list."""
    if not val or val == "\\N":
        return []
    if isinstance(val, list):
        return val
    try:
        parsed = json.loads(val)
        if isinstance(parsed, list):
            return [str(c) for c in parsed]
    except Exception:
        pass
    try:
        parsed = ast.literal_eval(val)
        if isinstance(parsed, list):
            return [str(c) for c in parsed]
    except Exception:
        pass
    return []


def parse_embedding(val: Any) -> Optional[np.ndarray]:
    """Safely parse 768-dim float embedding from string or list."""
    if val is None or val == "" or val == "\\N":
        return None
    if isinstance(val, np.ndarray):
        return val.astype(np.float32)
    if isinstance(val, (list, tuple)):
        return np.array(val, dtype=np.float32)
    if isinstance(val, str):
        val = val.strip()
        if not val or val == "[]":
            return None
        try:
            arr = json.loads(val)
            return np.array(arr, dtype=np.float32)
        except Exception:
            try:
                arr = ast.literal_eval(val)
                return np.array(arr, dtype=np.float32)
            except Exception as e:
                logger.warning(f"Could not parse embedding string: {e}")
                return None
    return None


class AmazonProductsLoader:
    """Efficient streaming and batch loader for products.csv."""

    def __init__(self, csv_path: Union[str, Path] = "products.csv"):
        self.csv_path = Path(csv_path)
        if not self.csv_path.exists():
            raise FileNotFoundError(f"Dataset file not found at: {self.csv_path.resolve()}")

    def stream_records(
        self,
        limit: Optional[int] = None,
        load_embeddings: bool = True,
        min_title_len: int = 5,
    ) -> Generator[ProductRecord, None, None]:
        """Stream product records row-by-row to keep memory usage low.

        Args:
            limit: Maximum number of valid records to yield.
            load_embeddings: Whether to parse the 768d embedding vector.
            min_title_len: Minimum title length to filter noisy/empty rows.
        """
        count = 0
        with open(self.csv_path, mode="r", encoding="utf-8", errors="replace") as f:
            reader = csv.DictReader(f)
            for row in reader:
                title = (row.get("title") or "").strip()
                if len(title) < min_title_len or title == "\\N":
                    continue

                brand = (row.get("brand") or "").strip()
                if brand == "\\N":
                    brand = ""

                features = (row.get("features_text") or "").strip()
                description = (row.get("description_text") or "").strip()
                main_cat = (row.get("main_category") or "").strip()

                emb = None
                if load_embeddings:
                    emb = parse_embedding(row.get("embedding"))

                record = ProductRecord(
                    parent_asin=row.get("parent_asin", ""),
                    title=title,
                    brand=brand,
                    price=parse_float(row.get("price")),
                    average_rating=parse_float(row.get("average_rating")),
                    rating_number=parse_int(row.get("rating_number")),
                    main_category=main_cat if main_cat != "\\N" else "",
                    categories=parse_categories(row.get("categories")),
                    features_text=features if features != "\\N" else "",
                    description_text=description if description != "\\N" else "",
                    embedding=emb,
                )
                yield record
                count += 1
                if limit and count >= limit:
                    break

    def load_batch(
        self,
        n_samples: int = 1000,
        load_embeddings: bool = True,
        shuffle: bool = False,
        random_seed: int = 42,
    ) -> List[ProductRecord]:
        """Load a batch of product records into memory."""
        records = list(self.stream_records(limit=n_samples, load_embeddings=load_embeddings))
        if shuffle:
            rng = np.random.default_rng(random_seed)
            rng.shuffle(records)
        return records

    def load_dataframe(
        self,
        limit: Optional[int] = None,
        load_embeddings: bool = False,
    ) -> pd.DataFrame:
        """Load data into a pandas DataFrame."""
        if load_embeddings:
            records = list(self.stream_records(limit=limit, load_embeddings=True))
            data = [
                {
                    "parent_asin": r.parent_asin,
                    "title": r.title,
                    "brand": r.brand,
                    "price": r.price,
                    "average_rating": r.average_rating,
                    "rating_number": r.rating_number,
                    "main_category": r.main_category,
                    "features_text": r.features_text,
                    "description_text": r.description_text,
                    "embedding": r.embedding,
                }
                for r in records
            ]
            return pd.DataFrame(data)
        else:
            usecols = [
                "parent_asin",
                "title",
                "brand",
                "price",
                "average_rating",
                "rating_number",
                "main_category",
                "categories",
                "features_text",
                "description_text",
            ]
            df = pd.read_csv(self.csv_path, nrows=limit, usecols=usecols)
            return df
