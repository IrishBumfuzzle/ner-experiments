"""Product knowledge graph built from NER entities.

Every entity mention becomes a :class:`Triple` ``(product:<asin>, predicate,
<normalised value>)``:

=================  ================  ============
label              predicate         object type
=================  ================  ============
BRAND              hasBrand          Brand
PRODUCT_TYPE       isA               ProductType
COMPATIBLE_DEVICE  compatibleWith    Device
MATERIAL           madeOf            Material
COLOR_ATTR         hasAttribute      Attribute
=================  ================  ============

Normalisation (:class:`KGNormalizer`): whitespace/punctuation/casing, brand
canonicalisation (alias map, the product's ``brand_hint`` metadata incl.
initials such as "UA" -> "Under Armour", and brand casing learned from the
catalog), material synonyms ("PC" / "Hard PC" -> "Polycarbonate"), product-type
singularisation, attribute synonyms, device maker/family casing and elliptical
device expansion ("iPhone 14, 14 Pro" -> "iPhone 14", "iPhone 14 Pro"; "Galaxy
S22, S21" -> "Galaxy S21"; "iPhone 12/12 Pro" in one span is split first).

Each triple carries confidence and provenance (asin, surface text, char span,
NER label, model version, ``judge_verified``, route ``auto`` / ``judge`` /
``human``). :class:`KnowledgeGraph` dedupes triples into :class:`KGEdge` (support
= number of mentions), exports JSONL, neo4j-admin CSVs and (if installed)
NetworkX, and supports audit sampling with a Wilson-interval precision estimate.
"""

import csv
import json
import logging
import math
import random
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

from ecommerce_ner.llm_guidelines import EDGE_STRIP, clean_meta, to_span_tuples

logger = logging.getLogger(__name__)

RELATIONS: Dict[str, Tuple[str, str]] = {
    "BRAND": ("hasBrand", "Brand"),
    "PRODUCT_TYPE": ("isA", "ProductType"),
    "COMPATIBLE_DEVICE": ("compatibleWith", "Device"),
    "MATERIAL": ("madeOf", "Material"),
    "COLOR_ATTR": ("hasAttribute", "Attribute"),
}
NEO4J_REL_TYPES = {"hasBrand": "HAS_BRAND", "isA": "IS_A", "compatibleWith": "COMPATIBLE_WITH",
                   "madeOf": "MADE_OF", "hasAttribute": "HAS_ATTRIBUTE"}
ROUTES = ("auto", "judge", "human")
_ROUTE_RANK = {"auto": 0, "judge": 1, "human": 2}

DEFAULT_MATERIAL_SYNONYMS: Dict[str, str] = {
    "pc": "Polycarbonate", "hard pc": "Polycarbonate", "polycarbonate": "Polycarbonate",
    "hard polycarbonate": "Polycarbonate", "pc plastic": "Polycarbonate", "polycarbonate pc": "Polycarbonate",
    "tpu": "TPU", "soft tpu": "TPU", "thermoplastic polyurethane": "TPU", "flexible tpu": "TPU",
    "silicone": "Silicone", "silicon": "Silicone", "soft silicone": "Silicone", "liquid silicone": "Silicone",
    "silica gel": "Silicone",
    "pu leather": "PU Leather", "pu": "PU Leather", "faux leather": "PU Leather", "vegan leather": "PU Leather",
    "synthetic leather": "PU Leather", "leatherette": "PU Leather", "pu faux leather": "PU Leather",
    "leather": "Leather", "genuine leather": "Genuine Leather", "real leather": "Genuine Leather",
    "aluminum": "Aluminum", "aluminium": "Aluminum", "aluminum alloy": "Aluminum", "aluminium alloy": "Aluminum",
    "tempered glass": "Tempered Glass", "9h tempered glass": "Tempered Glass",
    "carbon fiber": "Carbon Fiber", "carbon fibre": "Carbon Fiber",
    "stainless steel": "Stainless Steel", "hard plastic": "Plastic", "plastic": "Plastic",
    "abs": "ABS", "abs plastic": "ABS", "nylon": "Nylon", "metal": "Metal",
}
DEFAULT_ATTRIBUTE_SYNONYMS: Dict[str, str] = {
    "grey": "Gray", "ultrathin": "Ultra Thin", "ultra thin": "Ultra Thin", "shock proof": "Shockproof",
    "shockproof": "Shockproof", "water proof": "Waterproof", "waterproof": "Waterproof",
    "anti scratch": "Anti Scratch", "scratch proof": "Anti Scratch", "heavy duty": "Heavy Duty",
    "transparent": "Transparent", "crystal clear": "Clear", "clear": "Clear",
}
DEFAULT_BRAND_ALIASES: Dict[str, str] = {}
#: first-token device aliases (lowercased) -> replacement tokens
DEFAULT_DEVICE_ALIASES: Dict[str, str] = {"iwatch": "Apple Watch"}
DEVICE_MAKERS: Dict[str, Tuple[str, ...]] = {
    "apple": ("iphone", "ipad", "airpods", "ipod", "macbook", "imac"),
    "samsung": ("galaxy",),
    "google": ("pixel",),
}
DEVICE_FAMILY_CASING = {"iphone": "iPhone", "ipad": "iPad", "airpods": "AirPods", "ipod": "iPod",
                        "macbook": "MacBook", "imac": "iMac", "iwatch": "iWatch", "galaxy": "Galaxy",
                        "pixel": "Pixel", "oneplus": "OnePlus", "moto": "Moto"}
_MODEL_TOKEN = re.compile(r"^(\d+[a-z]{0,2}|[a-z]{1,2}\d+[a-z]{0,2}|se|xs|xr|x|fe)$", re.IGNORECASE)
_UPPER_MODEL = re.compile(r"^([a-z]{1,2}\d+[a-z]{0,2}|se|xs|xr|fe|\d+g)$", re.IGNORECASE)
_VARIANT_WORDS = {"pro", "max", "plus", "mini", "ultra", "lite", "fe"}
_NO_SINGULAR = {"glasses", "series", "electronics", "airpods", "earbuds", "headphones", "earphones", "pants",
                # singular nouns ending in -s, and plural-only nouns
                "lens", "canvas", "gas", "atlas", "news", "sunglasses", "eyeglasses", "goggles", "scissors",
                "pliers", "tweezers", "binoculars", "shorts", "leggings", "tights", "jeans", "trousers",
                "overalls", "clothes"}
#: a bare number, incl. decimal sizes ("11", "12.9")
_NUMBER = re.compile(r"^\d+(?:\.\d+)?$")
#: letter-prefixed series code ("S21", "A52")
_SERIES_CODE = re.compile(r"^[a-z]{1,2}\d+[a-z]{0,2}$", re.IGNORECASE)


def _clean(surface: str) -> str:
    return " ".join(str(surface).split()).strip(EDGE_STRIP)


def spaced_key(text: str) -> str:
    """Casefolded alphanumeric tokens joined by one space ("Ultra-Thin" -> "ultra thin")."""
    return " ".join(re.findall(r"[0-9a-z]+", str(text).casefold()))


def compact_key(text: str) -> str:
    """Casefolded alphanumerics only ("De-Bin", "DeBin" -> "debin")."""
    return "".join(re.findall(r"[0-9a-z]+", str(text).casefold()))


def _titlecase_word(w: str) -> str:
    if not w:
        return w
    if w.islower():
        return w[0].upper() + w[1:]
    return w


# --------------------------------------------------------------------------- normalisation


class KGNormalizer:
    """Canonical values for KG objects. All maps are keyed by :func:`spaced_key`
    (materials, attributes) or :func:`compact_key` (brands)."""

    def __init__(self, brand_aliases: Optional[Mapping[str, str]] = None,
                 material_synonyms: Optional[Mapping[str, str]] = None,
                 attribute_synonyms: Optional[Mapping[str, str]] = None,
                 device_aliases: Optional[Mapping[str, str]] = None,
                 expand_elliptical_devices: bool = True):
        self.brand_aliases = {compact_key(k): v for k, v in {**DEFAULT_BRAND_ALIASES, **(brand_aliases or {})}.items()}
        self.material_synonyms = {spaced_key(k): v for k, v in
                                  {**DEFAULT_MATERIAL_SYNONYMS, **(material_synonyms or {})}.items()}
        self.attribute_synonyms = {spaced_key(k): v for k, v in
                                   {**DEFAULT_ATTRIBUTE_SYNONYMS, **(attribute_synonyms or {})}.items()}
        self.device_aliases = {k.casefold(): v for k, v in {**DEFAULT_DEVICE_ALIASES, **(device_aliases or {})}.items()}
        self.expand_elliptical_devices = expand_elliptical_devices
        self._brand_forms: Dict[str, Counter] = {}

    # -- brands

    def learn_brands(self, brand_hints: Iterable[Any]) -> None:
        """Learn canonical brand casing from catalog metadata (most frequent form per key)."""
        for b in brand_hints:
            b = _clean(clean_meta(b))
            if b:
                self._brand_forms.setdefault(compact_key(b), Counter())[b] += 1

    def normalize_brand(self, surface: str, brand_hint: Any = None) -> str:
        s = _clean(surface)
        k = compact_key(s)
        if k in self.brand_aliases:
            return self.brand_aliases[k]
        hint = _clean(clean_meta(brand_hint))
        if hint:
            hk = compact_key(hint)
            words = re.findall(r"[0-9A-Za-z]+", hint)
            initials = "".join(w[0] for w in words).casefold() if len(words) >= 2 else None
            if k == hk or (initials and k == initials):
                return self._brand_forms[hk].most_common(1)[0][0] if hk in self._brand_forms else hint
        if k in self._brand_forms:
            return self._brand_forms[k].most_common(1)[0][0]
        return " ".join(_titlecase_word(w) for w in s.split()) if s.islower() else s

    # -- materials / types / attributes

    def normalize_material(self, surface: str) -> str:
        k = spaced_key(surface)
        if k in self.material_synonyms:
            return self.material_synonyms[k]
        for prefix in ("premium ", "soft ", "hard ", "durable ", "high quality "):
            if k.startswith(prefix) and k[len(prefix):] in self.material_synonyms:
                return self.material_synonyms[k[len(prefix):]]
        return " ".join(_titlecase_word(w) for w in _clean(surface).split())

    def normalize_product_type(self, surface: str) -> str:
        words = [_titlecase_word(w) for w in _clean(surface).split()]
        if words:
            last = words[-1]
            low = last.casefold()
            if low not in _NO_SINGULAR and len(low) > 3:
                if low.endswith("ies") and len(low) > 4:  # "Batteries" -> "Battery" (not "Ties" -> "Ty")
                    last = last[:-3] + "y"
                elif low.endswith(("sses", "shes", "ches", "xes")):
                    last = last[:-2]
                elif low.endswith("s") and not low.endswith(("ss", "us", "is")):
                    last = last[:-1]
            words[-1] = last
        return " ".join(words)

    def normalize_attribute(self, surface: str) -> str:
        k = spaced_key(surface)
        if k in self.attribute_synonyms:
            return self.attribute_synonyms[k]
        return " ".join(w[0].upper() + w[1:] for w in k.split()) if k else _clean(surface)

    # -- devices

    @staticmethod
    def split_device_mention(surface: str) -> List[str]:
        """"iPhone 12/12 Pro" -> ["iPhone 12", "12 Pro"] (splits on '/', ',', ';', '&')."""
        parts = [_clean(p) for p in re.split(r"\s*[/,;&]\s*", str(surface))]
        return [p for p in parts if p]

    @staticmethod
    def _is_elliptical(tokens: Sequence[str]) -> bool:
        if not tokens:
            return False
        first = tokens[0].casefold()
        return bool(_MODEL_TOKEN.match(first)) or first in _VARIANT_WORDS or first == "series"

    @staticmethod
    def _expand(prev: Sequence[str], tokens: Sequence[str]) -> List[str]:
        low = [t.casefold() for t in prev]
        # Model token of the previous device; decimal sizes count ("iPad Pro 12.9").
        d = next((i for i, t in enumerate(low) if i > 0 and (_MODEL_TOKEN.match(t) or _NUMBER.match(t))), None)
        family = list(prev[:d]) if d is not None else list(prev)
        first = tokens[0].casefold()
        if first == "series":
            fam_low = [t.casefold() for t in family]
            if "series" in fam_low:
                family = family[:fam_low.index("series")]
            return family + list(tokens)
        if first in _VARIANT_WORDS and not _MODEL_TOKEN.match(first):
            if any(_NUMBER.match(t) for t in tokens[1:]):
                return family + list(tokens)  # "AirPods 3" + "Pro 2" -> "AirPods Pro 2"
            base = list(prev[:d + 1]) if d is not None else list(prev)
            return base + list(tokens)
        if (d is not None and _SERIES_CODE.match(first) and _NUMBER.match(low[d])
                and len(family) > 1):
            # Different series ("Galaxy Note 20" + "S21"): keep only a known
            # device family name ("Galaxy S21"), else do not expand.
            if family[0].casefold() in DEVICE_FAMILY_CASING:
                return family[:1] + list(tokens)
            return list(tokens)
        if first == "se" and family and family[-1].casefold() == "series":
            family = family[:-1]  # "Apple Watch Series 9, SE" -> "Apple Watch SE"
        return family + list(tokens)

    def _canonical_device(self, tokens: Sequence[str]) -> str:
        toks = list(tokens)
        if toks and toks[0].casefold() in self.device_aliases:
            toks = self.device_aliases[toks[0].casefold()].split() + toks[1:]
        if len(toks) > 1 and toks[1].casefold() in DEVICE_MAKERS.get(toks[0].casefold(), ()):
            toks = toks[1:]
        out = []
        for i, t in enumerate(toks):
            low = t.casefold()
            if low in DEVICE_FAMILY_CASING:
                out.append(DEVICE_FAMILY_CASING[low])
            elif i > 0 and _UPPER_MODEL.match(low):
                out.append(t.upper())
            elif low in _VARIANT_WORDS or t.islower():
                out.append(t[0].upper() + t[1:])
            else:
                out.append(t)
        return " ".join(out)

    def normalize_devices(self, surfaces: Sequence[str]) -> List[List[str]]:
        """Canonical device names for the device mentions of ONE title, in reading
        order. Returns one list per mention (a mention like "iPhone 12/12 Pro"
        yields two devices); elliptical mentions are expanded from the previous
        device in the same title."""
        out: List[List[str]] = []
        prev: Optional[List[str]] = None
        for surface in surfaces:
            names = []
            for part in self.split_device_mention(surface):
                toks = part.split()
                if self.expand_elliptical_devices and prev and self._is_elliptical(toks):
                    toks = self._expand(prev, toks)
                if not self._is_elliptical(toks):
                    prev = toks
                names.append(self._canonical_device(toks))
            out.append(names or [_clean(surface)])
        return out

    def normalize_device(self, surface: str) -> str:
        return self.normalize_devices([surface])[0][0]

    def object_key(self, object_type: str, name: str) -> str:
        return compact_key(name) if object_type == "Brand" else spaced_key(name)


# --------------------------------------------------------------------------- triples


@dataclass
class Triple:
    """One entity mention as a KG statement, with provenance."""

    subject: str             # "product:<asin>"
    predicate: str           # hasBrand | isA | compatibleWith | madeOf | hasAttribute
    object: str              # canonical display value
    object_type: str         # Brand | ProductType | Device | Material | Attribute
    object_id: str           # "<object_type>:<key>"
    asin: str
    label: str               # NER label
    surface: str             # exact text in the title
    start: int
    end: int
    confidence: float = 1.0
    route: str = "auto"      # auto | judge | human
    judge_verified: bool = False
    model_version: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def extract_triples(record: Mapping[str, Any], entities: Optional[Sequence[Any]] = None, *,
                    normalizer: Optional[KGNormalizer] = None, model_version: Optional[str] = None,
                    route: str = "auto", judge_verified: bool = False,
                    min_confidence: float = 0.0) -> List[Triple]:
    """Triples for one product.

    ``record`` needs ``parent_asin`` and ``text`` (``brand_hint`` used for brand
    canonicalisation). ``entities`` defaults to ``record["entities"]``; each may be
    ``[s, e, label]`` or a prediction dict (``start_char/end_char/label/score``),
    and a dict may override ``route``, ``judge_verified`` and ``model_version``
    per span. Entities without a score get confidence 1.0.
    """
    if route not in ROUTES:
        raise ValueError(f"route must be one of {ROUTES}")
    norm = normalizer or KGNormalizer()
    text = record.get("text") or record.get("title") or ""
    asin = str(record.get("parent_asin") or record.get("asin") or "")
    if not asin:
        raise ValueError("record needs a parent_asin")
    brand_hint = record.get("brand_hint", record.get("brand"))
    ents = record.get("entities", []) if entities is None else entities

    rows: List[Tuple[int, int, str, Dict[str, Any]]] = []
    for ent in ents:
        (s, e, lab), = to_span_tuples([ent])
        meta = dict(ent) if isinstance(ent, Mapping) else {}
        if lab not in RELATIONS or not (0 <= s < e <= len(text)):
            continue
        rows.append((s, e, lab, meta))
    rows.sort(key=lambda r: (r[0], r[1]))

    device_rows = [r for r in rows if r[2] == "COMPATIBLE_DEVICE"]
    device_names = dict(zip([(r[0], r[1]) for r in device_rows],
                            norm.normalize_devices([text[r[0]:r[1]] for r in device_rows])))

    triples: List[Triple] = []
    for s, e, lab, meta in rows:
        conf = float(meta.get("score", meta.get("confidence", 1.0)) if meta else 1.0)
        if conf < min_confidence:
            continue
        surface = text[s:e]
        predicate, otype = RELATIONS[lab]
        if lab == "BRAND":
            names = [norm.normalize_brand(surface, brand_hint)]
        elif lab == "PRODUCT_TYPE":
            names = [norm.normalize_product_type(surface)]
        elif lab == "MATERIAL":
            names = [norm.normalize_material(surface)]
        elif lab == "COLOR_ATTR":
            names = [norm.normalize_attribute(surface)]
        else:
            names = device_names[(s, e)]
        for name in names:
            if not name:
                continue
            triples.append(Triple(
                subject=f"product:{asin}", predicate=predicate, object=name, object_type=otype,
                object_id=f"{otype}:{norm.object_key(otype, name)}", asin=asin, label=lab, surface=surface,
                start=s, end=e, confidence=conf, route=meta.get("route", route),
                judge_verified=bool(meta.get("judge_verified", judge_verified)),
                model_version=meta.get("model_version", model_version)))
    return triples


# --------------------------------------------------------------------------- graph


@dataclass
class KGEdge:
    """A deduplicated (subject, predicate, object) statement."""

    subject: str
    predicate: str
    object_id: str
    object: str
    object_type: str
    support: int = 0
    confidence: float = 0.0          # max over mentions
    confidence_sum: float = 0.0
    routes: Dict[str, int] = field(default_factory=dict)
    judge_verified: bool = False     # any supporting mention was Judge-verified
    model_versions: List[str] = field(default_factory=list)
    evidence: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def mean_confidence(self) -> float:
        return self.confidence_sum / self.support if self.support else 0.0

    @property
    def route(self) -> str:
        """Strongest route among supporting mentions (human > judge > auto)."""
        return max(self.routes, key=lambda r: _ROUTE_RANK.get(r, -1)) if self.routes else "auto"

    @property
    def key(self) -> Tuple[str, str, str]:
        return (self.subject, self.predicate, self.object_id)

    def add(self, t: Triple) -> None:
        self.support += 1
        self.confidence = max(self.confidence, t.confidence)
        self.confidence_sum += t.confidence
        self.routes[t.route] = self.routes.get(t.route, 0) + 1
        self.judge_verified = self.judge_verified or t.judge_verified
        if t.model_version and t.model_version not in self.model_versions:
            self.model_versions.append(t.model_version)
        self.evidence.append({"asin": t.asin, "surface": t.surface, "start": t.start, "end": t.end,
                              "label": t.label, "confidence": t.confidence, "route": t.route,
                              "judge_verified": t.judge_verified, "model_version": t.model_version})

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d.update(mean_confidence=round(self.mean_confidence, 4), route=self.route)
        return d


class KnowledgeGraph:
    """In-memory product KG with dedupe / support counting and exports."""

    def __init__(self, normalizer: Optional[KGNormalizer] = None):
        self.normalizer = normalizer or KGNormalizer()
        self.products: Dict[str, Dict[str, Any]] = {}
        self.entities: Dict[str, Dict[str, Any]] = {}
        self.edges: Dict[Tuple[str, str, str], KGEdge] = {}
        self.n_mentions = 0

    def __len__(self) -> int:
        return len(self.edges)

    def __iter__(self) -> Iterator[KGEdge]:
        return iter(self.edges.values())

    # -- building

    def add_product(self, asin: str, title: Optional[str] = None, category: Any = None,
                    brand_hint: Any = None) -> str:
        pid = f"product:{asin}"
        node = self.products.setdefault(pid, {"id": pid, "asin": asin, "title": None, "category": None,
                                              "brand_hint": None})
        for k, v in (("title", title), ("category", clean_meta(category) or None),
                     ("brand_hint", clean_meta(brand_hint) or None)):
            if v and not node[k]:
                node[k] = v
        return pid

    def add_triple(self, t: Triple) -> KGEdge:
        self.add_product(t.asin)
        ent = self.entities.setdefault(t.object_id, {"id": t.object_id, "type": t.object_type, "name": t.object,
                                                     "aliases": Counter()})
        ent["aliases"][t.surface] += 1
        edge = self.edges.get((t.subject, t.predicate, t.object_id))
        if edge is None:
            edge = KGEdge(t.subject, t.predicate, t.object_id, ent["name"], t.object_type)
            self.edges[edge.key] = edge
        edge.add(t)
        self.n_mentions += 1
        return edge

    def add_triples(self, triples: Iterable[Triple]) -> int:
        n = 0
        for t in triples:
            self.add_triple(t)
            n += 1
        return n

    def add_record(self, record: Mapping[str, Any], entities: Optional[Sequence[Any]] = None, *,
                   model_version: Optional[str] = None, route: str = "auto", judge_verified: bool = False,
                   min_confidence: float = 0.0) -> List[Triple]:
        """Extract + add the triples of one product (see :func:`extract_triples`)."""
        asin = str(record.get("parent_asin") or record.get("asin") or "")
        self.add_product(asin, record.get("text") or record.get("title"),
                         record.get("category", record.get("main_category")),
                         record.get("brand_hint", record.get("brand")))
        triples = extract_triples(record, entities, normalizer=self.normalizer, model_version=model_version,
                                  route=route, judge_verified=judge_verified, min_confidence=min_confidence)
        self.add_triples(triples)
        return triples

    # -- queries

    def stats(self) -> Dict[str, Any]:
        by_pred = Counter(e.predicate for e in self)
        by_route = Counter(e.route for e in self)
        ent_types = Counter(v["type"] for v in self.entities.values())
        return {"products": len(self.products), "entities": len(self.entities),
                "entities_by_type": dict(ent_types), "edges": len(self.edges), "mentions": self.n_mentions,
                "edges_by_predicate": dict(by_pred), "edges_by_route": dict(by_route),
                "judge_verified_edges": sum(e.judge_verified for e in self)}

    def objects_of(self, asin: str, predicate: Optional[str] = None) -> List[str]:
        pid = f"product:{asin}"
        return [e.object for e in self if e.subject == pid and (predicate is None or e.predicate == predicate)]

    def entity_support(self, object_id: str) -> int:
        """Number of distinct products linked to an entity node."""
        return len({e.subject for e in self if e.object_id == object_id})

    # -- export

    def _edge_row(self, e: KGEdge) -> Dict[str, Any]:
        d = e.to_dict()
        d["subject_title"] = self.products.get(e.subject, {}).get("title")
        return d

    def to_jsonl(self, path: Union[str, Path]) -> Path:
        """One JSON line per deduplicated edge (with provenance evidence)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for e in self:
                f.write(json.dumps(self._edge_row(e), ensure_ascii=False) + "\n")
        return path

    @classmethod
    def from_jsonl(cls, path: Union[str, Path], normalizer: Optional[KGNormalizer] = None) -> "KnowledgeGraph":
        kg = cls(normalizer)
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                d = json.loads(line)
                asin = d["subject"].split(":", 1)[1]
                kg.add_product(asin, d.get("subject_title"))
                for ev in d.get("evidence", []):
                    kg.add_triple(Triple(subject=d["subject"], predicate=d["predicate"], object=d["object"],
                                         object_type=d["object_type"], object_id=d["object_id"], asin=ev["asin"],
                                         label=ev["label"], surface=ev["surface"], start=ev["start"], end=ev["end"],
                                         confidence=ev["confidence"], route=ev["route"],
                                         judge_verified=ev["judge_verified"], model_version=ev["model_version"]))
        return kg

    def to_neo4j_csv(self, out_dir: Union[str, Path], array_delimiter: str = ";") -> Dict[str, Any]:
        """Write ``products.csv``, ``entities.csv``, ``relationships.csv`` in
        neo4j-admin import format; returns their paths and the import command."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)

        def arr(values: Iterable[Any]) -> str:
            return array_delimiter.join(str(v).replace(array_delimiter, " ") for v in values)

        paths = {"products": out / "products.csv", "entities": out / "entities.csv",
                 "relationships": out / "relationships.csv"}
        with open(paths["products"], "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["id:ID", "asin", "title", "category", "brand_hint", ":LABEL"])
            for p in self.products.values():
                w.writerow([p["id"], p["asin"], p["title"] or "", p["category"] or "", p["brand_hint"] or "",
                            "Product"])
        with open(paths["entities"], "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["id:ID", "name", "aliases:string[]", ":LABEL"])
            for ent in self.entities.values():
                w.writerow([ent["id"], ent["name"], arr(sorted(ent["aliases"])), f"Entity{array_delimiter}{ent['type']}"])
        with open(paths["relationships"], "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow([":START_ID", ":END_ID", ":TYPE", "support:int", "confidence:float", "mean_confidence:float",
                        "route", "routes:string[]", "judge_verified:boolean", "model_versions:string[]"])
            for e in self:
                w.writerow([e.subject, e.object_id, NEO4J_REL_TYPES.get(e.predicate, e.predicate.upper()), e.support,
                            round(e.confidence, 4), round(e.mean_confidence, 4), e.route, arr(sorted(e.routes)),
                            "true" if e.judge_verified else "false", arr(e.model_versions)])
        cmd = ("neo4j-admin database import full --overwrite-destination "
               f"--array-delimiter='{array_delimiter}' --nodes={paths['products'].name} "
               f"--nodes={paths['entities'].name} --relationships={paths['relationships'].name} neo4j")
        return {**{k: str(v) for k, v in paths.items()}, "import_command": cmd}

    def to_networkx(self):
        """``networkx.MultiDiGraph`` (requires networkx, which is not a dependency)."""
        try:
            import networkx as nx
        except ImportError as e:  # pragma: no cover - depends on environment
            raise ImportError("to_networkx() needs networkx (pip install networkx)") from e
        g = nx.MultiDiGraph()
        for p in self.products.values():
            g.add_node(p["id"], kind="Product", **{k: v for k, v in p.items() if k != "id"})
        for ent in self.entities.values():
            g.add_node(ent["id"], kind=ent["type"], name=ent["name"], aliases=dict(ent["aliases"]))
        for e in self:
            g.add_edge(e.subject, e.object_id, key=e.predicate, predicate=e.predicate, support=e.support,
                       confidence=e.confidence, route=e.route, judge_verified=e.judge_verified)
        return g

    # -- audit

    def sample_for_audit(self, n: int, seed: int = 0,
                         where: Optional[Union[Mapping[str, Any], Callable[[Dict[str, Any]], bool]]] = None
                         ) -> List[Dict[str, Any]]:
        """Uniform random sample of ``n`` edges (without replacement) for manual audit.

        ``where`` filters on :meth:`KGEdge.to_dict` fields: a callable, or a dict
        where a scalar must equal the field (or be contained in it, for list/dict
        fields such as ``routes``) and a list/tuple/set means "any of". E.g.
        ``{"routes": "auto"}`` = edges with any auto-ingested support,
        ``{"route": "judge", "judge_verified": True}``, ``{"predicate": ["isA", "madeOf"]}``.
        Each row gets ``title`` and an ``audit`` dict (``correct``: None to be filled).
        """
        rows = [self._edge_row(e) for e in sorted(self, key=lambda e: e.key)]
        if where is not None:
            rows = [r for r in rows if (where(r) if callable(where) else _matches(r, where))]
        rng = random.Random(seed)
        picked = rng.sample(rows, min(n, len(rows)))
        for r in picked:
            r["title"] = r.pop("subject_title")
            r["audit"] = {"correct": None, "notes": ""}
        return picked


def _matches(row: Mapping[str, Any], where: Mapping[str, Any]) -> bool:
    for k, want in where.items():
        have = row.get(k)
        wants = list(want) if isinstance(want, (list, tuple, set, frozenset)) else [want]
        if isinstance(have, (list, dict, set, tuple)):
            if not any(w in have for w in wants):
                return False
        elif have not in wants:
            return False
    return True


# --------------------------------------------------------------------------- audit precision


def wilson_interval(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    """Wilson score interval for a binomial proportion (default 95%)."""
    if n <= 0:
        return 0.0, 1.0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


@dataclass
class AuditEstimate:
    n: int
    n_correct: int
    precision: float
    ci_low: float
    ci_high: float
    confidence_level: float = 0.95
    n_unaudited: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def audit_precision(audited: Iterable[Union[bool, Mapping[str, Any], None]], key: str = "correct",
                    z: float = 1.96) -> AuditEstimate:
    """Precision of audited triples with a Wilson CI.

    Items may be bools, or rows from :meth:`KnowledgeGraph.sample_for_audit` with
    ``row["audit"][key]`` (or ``row[key]``) set to True/False; None = not audited
    yet (skipped and counted in ``n_unaudited``).
    """
    k = n = skipped = 0
    for item in audited:
        if isinstance(item, Mapping):
            val = item.get("audit", {}).get(key) if isinstance(item.get("audit"), Mapping) else None
            if val is None:
                val = item.get(key)
        else:
            val = item
        if val is None:
            skipped += 1
            continue
        n += 1
        k += bool(val)
    lo, hi = wilson_interval(k, n, z)
    level = round(math.erf(z / math.sqrt(2)), 4)
    return AuditEstimate(n=n, n_correct=k, precision=k / n if n else 0.0, ci_low=lo, ci_high=hi,
                         confidence_level=level, n_unaudited=skipped)


__all__ = [
    "RELATIONS", "ROUTES", "KGNormalizer", "Triple", "extract_triples", "KGEdge", "KnowledgeGraph",
    "wilson_interval", "AuditEstimate", "audit_precision", "spaced_key", "compact_key",
]
