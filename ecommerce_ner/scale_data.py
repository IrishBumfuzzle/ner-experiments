"""Data for the BADGE-vs-random-at-scale study: fetch, dedupe, strata, splits.

Source: the raw Amazon Reviews 2023 metadata of Cell Phones & Accessories
(``McAuley-Lab/Amazon-Reviews-2023``, ~4 GB JSONL, ~1.3M items). ``products.csv``
is an ordered subsequence of it that lost the ``categories`` path, so every
title, the existing 88k included, takes its sub-category from the raw file.

Pipeline (design spec section 6, steps 1-2):

1. ``stream_metadata``   raw file -> slim JSONL (parent_asin, title, store,
   main_category, categories, rating_number). Streamed with Range-resume, the
   raw file is never stored.
2. ``dedupe_exact``      one row per case/whitespace-normalised title; rows of
   the existing 88k win over new ones.
3. ``assign_strata``     every row gets ``subcat_l2`` (``categories[1]``) and
   ``subcat_l3`` (``categories[1] > categories[2]``); ``stratum`` is the one the
   test set is stratified on (level 3 by default in ``scale_prep``). Rare values
   fall back to level 2, then to "other"; "uncategorised" without a path.
4. ``make_splits``       stratified test (``test_per_stratum`` per stratum),
   random dev, random pool (new titles + the existing 88k), all disjoint,
   seeded, with a manifest that records everything needed to reproduce it.

``main_category`` is kept as a recorded field and never stratified on.
"""

import hashlib
import json
import logging
import os
import time
import urllib.error
import urllib.request
import http.client
from dataclasses import dataclass, field
from pathlib import Path
from typing import AbstractSet, Any, Dict, Iterator, List, Optional, Sequence, Set, Tuple, Union

import numpy as np

logger = logging.getLogger(__name__)

UNCATEGORISED = "uncategorised"
OTHER_STRATUM = "other"
HF_CELL_PHONES_URL = ("https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/"
                      "raw/meta_categories/meta_Cell_Phones_and_Accessories.jsonl")
SLIM_FIELDS = ("parent_asin", "title", "store", "main_category", "categories", "rating_number")
_BLOCK = 1 << 20


def normalise_title(title: str) -> str:
    """Lower-case with whitespace collapsed: the key of exact-duplicate detection."""
    return " ".join(str(title).lower().split())


def sub_category(categories: Any) -> str:
    """Second level of the categories path, or ``UNCATEGORISED``.

    ``['Cell Phones & Accessories', 'Cases, Holsters & Sleeves', 'Basic Cases']``
    -> ``Cases, Holsters & Sleeves``. Anything that is not a list with a
    non-empty second element (None, a string, a one-element path) has no
    sub-category.
    """
    if isinstance(categories, (list, tuple)) and len(categories) >= 2:
        second = str(categories[1]).strip() if categories[1] is not None else ""
        if second:
            return second
    return UNCATEGORISED


def parse_meta_line(line: Union[str, bytes], min_title_len: int = 5) -> Optional[Dict[str, Any]]:
    """Slim row of one raw metadata line; None for bad JSON, no ASIN or a short title."""
    try:
        d = json.loads(line)
    except (ValueError, UnicodeDecodeError):
        return None
    if not isinstance(d, dict):
        return None
    asin = d.get("parent_asin")
    title = d.get("title")
    if not isinstance(asin, str) or not asin or not isinstance(title, str):
        return None
    title = title.strip()
    if len(title) < min_title_len:
        return None
    cats = d.get("categories")
    cats = [str(c) if c is not None else "" for c in cats] if isinstance(cats, (list, tuple)) else []
    rn = d.get("rating_number")
    return {
        "parent_asin": asin,
        "title": title,
        "store": d.get("store") if isinstance(d.get("store"), str) else "",
        "main_category": d.get("main_category") if isinstance(d.get("main_category"), str) else "",
        "categories": cats,
        "rating_number": int(rn) if isinstance(rn, (int, float)) and rn == rn else None,
        "subcategory_raw": sub_category(cats),
    }


# ---------------------------------------------------------------------------
# Streaming fetch
# ---------------------------------------------------------------------------


def _blocks(source: str, offset: int) -> Iterator[bytes]:
    """Byte blocks of a URL (Range from ``offset``) or a local file (seek)."""
    if source.startswith(("http://", "https://")):
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        req = urllib.request.Request(source, headers=headers)
        with urllib.request.urlopen(req, timeout=120) as resp:
            if offset and resp.status != 206:
                raise OSError(f"server ignored the Range request (HTTP {resp.status})")
            while True:
                block = resp.read(_BLOCK)
                if not block:
                    return
                yield block
    else:
        with open(source, "rb") as f:
            f.seek(offset)
            while True:
                block = f.read(_BLOCK)
                if not block:
                    return
                yield block


def stream_metadata(
    source: Union[str, Path],
    out_path: Union[str, Path],
    min_title_len: int = 5,
    flush_bytes: int = 64 << 20,
    max_retries: int = 20,
    backoff_s: float = 2.0,
) -> Dict[str, int]:
    """Reduce the raw metadata file to slim JSONL rows, resumably.

    ``<out_path>.state.json`` stores the number of source bytes consumed (whole
    lines only), the output size at that point and the counters. A restart
    truncates the output back to the stored size and continues from the stored
    offset, so killed runs never leave duplicate or half-written rows. Dropped
    connections are retried from the exact offset (the HF CDN resets long
    streams). Returns ``{lines, kept, dropped_short, dropped_bad, bytes}``.
    """
    source = str(source)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    state_path = out_path.with_name(out_path.name + ".state.json")
    state = {"offset": 0, "out_bytes": 0, "lines": 0, "kept": 0, "dropped_short": 0, "dropped_bad": 0, "done": False}
    if state_path.exists() and out_path.exists():
        state.update(json.loads(state_path.read_text(encoding="utf-8")))
    if state["done"]:
        return {k: int(state[k]) for k in ("lines", "kept", "dropped_short", "dropped_bad")} | {"bytes": state["offset"]}

    mode = "r+b" if out_path.exists() else "wb"
    with open(out_path, mode) as out:
        out.truncate(state["out_bytes"])
        out.seek(state["out_bytes"])

        def save(done: bool = False) -> None:
            out.flush()
            os.fsync(out.fileno())
            state.update(out_bytes=out.tell(), done=done)
            tmp = state_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(state), encoding="utf-8")
            os.replace(tmp, state_path)

        def handle(line: bytes) -> None:
            if not line.strip():
                return
            state["lines"] += 1
            row = parse_meta_line(line, min_title_len)
            if row is None:
                try:
                    json.loads(line)
                    state["dropped_short"] += 1
                except ValueError:
                    state["dropped_bad"] += 1
                return
            out.write((json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8"))
            state["kept"] += 1

        last_save = state["offset"]
        attempt = 0
        while True:
            buf = b""
            try:
                for block in _blocks(source, state["offset"]):
                    attempt = 0
                    buf += block
                    *lines, buf = buf.split(b"\n")
                    for line in lines:
                        handle(line)
                        state["offset"] += len(line) + 1
                    if state["offset"] - last_save >= flush_bytes:
                        save()
                        last_save = state["offset"]
                        logger.info("fetch: %.2f GB consumed, %d kept", state["offset"] / 2**30, state["kept"])
                if buf:  # last line without trailing newline
                    handle(buf)
                    state["offset"] += len(buf)
                break
            except (OSError, urllib.error.URLError, http.client.HTTPException) as exc:
                attempt += 1
                if attempt > max_retries:
                    save()
                    raise
                logger.warning("fetch: connection lost at byte %d (%s); retry %d/%d",
                               state["offset"], exc, attempt, max_retries)
                time.sleep(min(backoff_s * attempt, 60))
        save(done=True)
    return {k: int(state[k]) for k in ("lines", "kept", "dropped_short", "dropped_bad")} | {"bytes": state["offset"]}


def read_slim(path: Union[str, Path]) -> List[Dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# ---------------------------------------------------------------------------
# Dedupe, strata, splits
# ---------------------------------------------------------------------------


def dedupe_exact(rows: Sequence[Dict[str, Any]], prefer: AbstractSet[str] = frozenset()) -> Tuple[List[Dict[str, Any]], int]:
    """One row per normalised title (first occurrence); a row whose
    ``parent_asin`` is in ``prefer`` replaces an earlier non-preferred one.
    Order of first appearance is kept. Also drops repeated ASINs."""
    keep: Dict[str, int] = {}
    out: List[Optional[Dict[str, Any]]] = []
    seen_asins: Set[str] = set()
    dropped = 0
    for row in rows:
        if row["parent_asin"] in seen_asins:
            dropped += 1
            continue
        key = normalise_title(row["title"])
        i = keep.get(key)
        if i is None:
            keep[key] = len(out)
            out.append(row)
            seen_asins.add(row["parent_asin"])
        elif row["parent_asin"] in prefer and out[i]["parent_asin"] not in prefer:
            seen_asins.discard(out[i]["parent_asin"])
            out[i] = row
            seen_asins.add(row["parent_asin"])
            dropped += 1
        else:
            dropped += 1
    return [r for r in out if r is not None], dropped


def sub_category_l3(categories: Any) -> str:
    """Third level of the categories path as ``"<level 2> > <level 3>"``; the
    level-2 value for a path that stops at level 2; ``UNCATEGORISED`` without one.

    ``['Cell Phones & Accessories', 'Cases, Holsters & Sleeves', 'Basic Cases']``
    -> ``Cases, Holsters & Sleeves > Basic Cases``.
    """
    second = sub_category(categories)
    if second != UNCATEGORISED and len(categories) >= 3 and categories[2] is not None:
        third = str(categories[2]).strip()
        if third:
            return f"{second} > {third}"
    return second


def _counts(values: Sequence[str]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for v in values:
        out[v] = out.get(v, 0) + 1
    return out


def assign_strata(rows: List[Dict[str, Any]], min_stratum: int, level: int = 2) -> Dict[str, int]:
    """Set ``row["subcat_l2"]``, ``row["subcat_l3"]`` and ``row["stratum"]`` (the
    one of the two named by ``level``, used to stratify the test set).

    Level 2: the second-level value, ``other`` when it has fewer than
    ``min_stratum`` titles. Level 3: the third-level value (``sub_category_l3``);
    a rare one falls back to its level-2 value (which then also holds the titles
    whose path stops at level 2), and a fallback group that is still rare becomes
    ``other``. Level-3 groups therefore nest in level-2 groups, except that
    ``other`` collects rare values of both. ``uncategorised`` stays its own group
    at both levels. Returns the stratum counts.
    """
    if level not in (2, 3):
        raise ValueError(f"level must be 2 or 3, got {level!r}")
    l2_raw = [sub_category(r.get("categories")) for r in rows]
    l2_counts = _counts(l2_raw)
    l2 = [s if (s == UNCATEGORISED or l2_counts[s] >= min_stratum) else OTHER_STRATUM for s in l2_raw]

    l3_raw = [sub_category_l3(r.get("categories")) for r in rows]
    l3_counts = _counts(l3_raw)
    l3_first = [s if (s == UNCATEGORISED or l3_counts[s] >= min_stratum) else s2 for s, s2 in zip(l3_raw, l2_raw)]
    first_counts = _counts(l3_first)
    l3 = [s if (s == UNCATEGORISED or first_counts[s] >= min_stratum) else OTHER_STRATUM for s in l3_first]

    out: Dict[str, int] = {}
    for row, a, b in zip(rows, l2, l3):
        row["subcat_l2"], row["subcat_l3"] = a, b
        row["stratum"] = a if level == 2 else b
        out[row["stratum"]] = out.get(row["stratum"], 0) + 1
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


@dataclass
class Splits:
    test: List[Dict[str, Any]]
    dev: List[Dict[str, Any]]
    pool: List[Dict[str, Any]]
    manifest: Dict[str, Any] = field(default_factory=dict)


def _count_by(rows: Sequence[Dict[str, Any]], key: str = "stratum") -> Dict[str, int]:
    out: Dict[str, int] = {}
    for r in rows:
        out[r[key]] = out.get(r[key], 0) + 1
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def make_splits(
    rows: Sequence[Dict[str, Any]],
    existing_asins: AbstractSet[str],
    seed: int = 42,
    test_per_stratum: int = 500,
    dev_size: int = 5000,
    pool_new: int = 400_000,
) -> Splits:
    """Stratified test, random dev, random pool; all disjoint.

    ``rows`` must be deduplicated and carry ``stratum`` (``assign_strata``).
    Test and dev are drawn from every row (existing or new) before the pool.
    The pool is every existing-88k row not in test/dev plus ``pool_new`` random
    new rows. Each returned row has ``is_existing``.
    """
    if len({normalise_title(r["title"]) for r in rows}) != len(rows):
        raise ValueError("make_splits needs deduplicated rows (exact normalised titles must be unique)")
    if any("stratum" not in r for r in rows):
        raise ValueError("make_splits needs rows with a stratum (run assign_strata first)")
    rng = np.random.default_rng(seed)
    rows = [dict(r, is_existing=r["parent_asin"] in existing_asins) for r in rows]

    by_stratum: Dict[str, List[int]] = {}
    for i, r in enumerate(rows):
        by_stratum.setdefault(r["stratum"], []).append(i)
    test_idx: List[int] = []
    for s in sorted(by_stratum):
        idx = np.asarray(by_stratum[s])
        take = rng.permutation(len(idx))[: min(test_per_stratum, len(idx))]
        test_idx.extend(int(idx[j]) for j in sorted(take))
    taken = set(test_idx)

    rest = [i for i in range(len(rows)) if i not in taken]
    dev_pick = rng.permutation(len(rest))[: min(dev_size, len(rest))]
    dev_idx = [rest[int(j)] for j in sorted(dev_pick)]
    taken.update(dev_idx)

    rest = [i for i in range(len(rows)) if i not in taken]
    existing = [i for i in rest if rows[i]["is_existing"]]
    new = [i for i in rest if not rows[i]["is_existing"]]
    new_pick = [new[int(j)] for j in rng.permutation(len(new))[: min(pool_new, len(new))]]
    pool_idx = existing + new_pick
    pool_idx = [pool_idx[int(j)] for j in rng.permutation(len(pool_idx))]

    splits = Splits(test=[rows[i] for i in test_idx], dev=[rows[i] for i in dev_idx], pool=[rows[i] for i in pool_idx])
    for name, part in (("test", splits.test), ("dev", splits.dev), ("pool", splits.pool)):
        for r in part:
            r["split"] = name
    splits.manifest = {
        "seed": seed, "test_per_stratum": test_per_stratum, "dev_size": dev_size, "pool_new": pool_new,
        "n_input_rows": len(rows), "n_test": len(splits.test), "n_dev": len(splits.dev), "n_pool": len(splits.pool),
        "n_pool_existing": len(existing), "n_pool_new": len(new_pick), "n_new_unused": len(new) - len(new_pick),
        "test_by_stratum": _count_by(splits.test), "dev_by_stratum": _count_by(splits.dev),
        "pool_by_stratum": _count_by(splits.pool), "strata": sorted(by_stratum),
        **({"test_by_subcat_l2": _count_by(splits.test, "subcat_l2"), "pool_by_subcat_l2": _count_by(splits.pool, "subcat_l2")}
           if all("subcat_l2" in r for r in rows) else {}),
        "checksum": hashlib.sha1("\n".join(r["parent_asin"] for r in splits.test + splits.dev + splits.pool)
                                 .encode()).hexdigest(),
    }
    assert_disjoint(splits)
    return splits


def assert_disjoint(splits: Splits) -> None:
    """Raise if test, dev and pool share an ASIN or a normalised title."""
    seen_asin: Dict[str, str] = {}
    seen_title: Dict[str, str] = {}
    for name, part in (("test", splits.test), ("dev", splits.dev), ("pool", splits.pool)):
        for r in part:
            for seen, key in ((seen_asin, r["parent_asin"]), (seen_title, normalise_title(r["title"]))):
                if key in seen:
                    raise ValueError(f"{key!r} is in both {seen[key]} and {name}")
                seen[key] = name


def write_splits(splits: Splits, out_dir: Union[str, Path]) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in ("test", "dev", "pool"):
        tmp = out_dir / f"{name}.jsonl.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            for r in getattr(splits, name):
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        os.replace(tmp, out_dir / f"{name}.jsonl")
    (out_dir / "manifest.json").write_text(json.dumps(splits.manifest, indent=2), encoding="utf-8")


def load_split(out_dir: Union[str, Path], name: str) -> List[Dict[str, Any]]:
    return read_slim(Path(out_dir) / f"{name}.jsonl")


def load_existing_asins(csv_path: Union[str, Path], chunksize: int = 200_000) -> Set[str]:
    """parent_asin column of products.csv only (the 722 MB file is never loaded whole)."""
    import pandas as pd
    out: Set[str] = set()
    for chunk in pd.read_csv(csv_path, usecols=["parent_asin"], dtype=str, chunksize=chunksize):
        out.update(chunk["parent_asin"].dropna())
    return out
