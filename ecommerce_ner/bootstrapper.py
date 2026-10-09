"""Weak supervision & silver annotation generator for bootstrapping e-commerce NER."""

import logging
import re
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple, Union

import spacy
from spacy.tokens import Doc, DocBin, Span

from ecommerce_ner.config import EntityTaxonomy, PipelineConfig
from ecommerce_ner.data_loader import AmazonProductsLoader, ProductRecord

logger = logging.getLogger(__name__)


class SilverAnnotationBootstrapper:
    """Generates initial silver training annotations using metadata and domain patterns."""

    def __init__(
        self,
        config: Optional[PipelineConfig] = None,
        nlp: Optional[spacy.language.Language] = None,
    ):
        self.config = config or PipelineConfig()
        self.taxonomy = self.config.taxonomy
        if nlp is not None:
            self.nlp = nlp
        else:
            try:
                self.nlp = spacy.load(self.config.base_spacy_model)
            except Exception:
                self.nlp = spacy.blank("en")

        self._compile_patterns()

    def _compile_patterns(self) -> None:
        """Compile regex patterns for e-commerce entities."""
        # Top known brands in dataset + tech ecosystem
        known_brands = [
            "OtterBox", "Supershieldz", "SAMSUNG", "Samsung", "kwmobile", "Spigen",
            "Mr.Shield", "Encased", "Asuwish", "Speck", "Amazon Renewed", "Bastmei",
            "iMangoo", "WSKEN", "MMOBIEL", "Anker", "Apple", "Google", "OnePlus",
            "Motorola", "Belkin", "JETech", "ESR", "UGREEN", "Baseus", "PopSockets",
            "Caseology", "Ringke", "Poetic", "Supcase", "Urban Armor Gear", "UAG",
            "Mous", "Incipio", "ZAGG", "InvisibleShield", "Tech21", "TUDIA", "TORRAS"
        ]
        # Sort by length descending so longer brand names match first
        brands_pattern = r"\b(?:" + "|".join(re.escape(b) for b in sorted(known_brands, key=len, reverse=True)) + r")\b"
        self.brand_regex = re.compile(brands_pattern, re.IGNORECASE)

        # Compatible devices regex
        devices_pattern = (
            r"\b(?:"
            # iPhone
            r"iPhone\s*(?:1[1-6]|X[sS]?|X[rR]|SE|[2-9])(?:\s*(?:Pro\s*Max|Pro|Plus|Mini|Max))?"
            r"|iPhone\s*1[1-6]"
            # Samsung Galaxy (Phones, Watches, Tabs)
            r"|Samsung\s*Galaxy\s*(?:S(?:2[0-5]|10|[2-9])|Z\s*(?:Fold|Flip)\s*\d*|Note\s*\d+|A\s*\d+|Tab\s*[A-Z\d]+|Watch\s*(?:Classic|Active\s*\d*|Ultra|\d+)?)(?:\s*(?:Ultra|Plus|\+|FE|5G|4[0-6]mm|\d+mm))?"
            r"|Galaxy\s*(?:S(?:2[0-5]|10|[2-9])|Z\s*(?:Fold|Flip)\s*\d*|Note\s*\d+|A\s*\d+|Tab\s*[A-Z\d]+|Watch\s*(?:Classic|Active\s*\d*|Ultra|\d+)?)(?:\s*(?:Ultra|Plus|\+|FE|5G|4[0-6]mm|\d+mm))?"
            # OnePlus
            r"|OnePlus\s*(?:1[0-2]|7T|8T|[2-9]|10|11|12|Nord)(?:\s*(?:Pro|T|5G))?"
            # Google Pixel
            r"|Google\s*Pixel\s*(?:[6-9]|Fold)(?:[-\s]*(?:Pro|a|XL|5G))?"
            r"|Pixel\s*(?:[6-9]|Fold)(?:[-\s]*(?:Pro|a|XL|5G))?"
            # iPad / Tablets / Watches
            r"|iPad\s*(?:Pro|Air|Mini)?(?:\s*(?:1[0-3](?:\.\d+)?|9\.7|10\.5|11|12\.9)(?:\s*inch|\")?)?"
            r"|Apple\s*Watch(?:\s*(?:Series\s*\d+|Ultra\s*\d*|SE|\d+mm))?"
            r"|AirPods(?:\s*(?:Pro|Max|\d+))?"
            r")\b"
        )
        self.device_regex = re.compile(devices_pattern, re.IGNORECASE)

        # Product types (sorted by length descending so multi-word phrases match before single words)
        product_types = [
            "Camera Lens Protector", "Screen Protector", "Tempered Glass Protector",
            "Wallet Case", "Kickstand Case", "Card Holder Case", "Bumper Case",
            "Heavy Duty Case", "Protective Case", "Cover Case", "Phone Case",
            "Tough Armor Case", "Tough Armor", "Armor Case", "Back Cover",
            "Silicone Case", "Clear Case", "Leather Case", "Hard Case",
            "Light Sensor Flex Cable", "Flex Cable", "Earspeaker", "Ear Speaker",
            "Charging Cable", "USB-C Cable", "Lightning Cable", "Type-C Cable",
            "Wireless Charger", "Car Charger", "Wall Charger", "Fast Charger",
            "Phone Stand", "Car Mount", "Desk Stand", "Magnetic Mount",
            "Power Bank", "Portable Charger", "Battery Case", "Stylus Pen",
            "Earphones", "Headphones", "Earbuds", "Audio Adapter",
            "Holster", "Belt Clip", "Lanyard Strap", "Armband",
            "Protector", "Case", "Cover", "Cable", "Charger", "Stand", "Mount", "Adapter"
        ]
        types_pattern = r"\b(?:" + "|".join(re.escape(pt) for pt in sorted(product_types, key=len, reverse=True)) + r")\b"
        self.product_type_regex = re.compile(types_pattern, re.IGNORECASE)

        # Materials
        materials = [
            "Tempered Metal Glass", "Tempered Glass", "Hard PC", "PC Hard Plastic",
            "Liquid Silicone", "TPU Silicone", "Thermoplastic Polyurethane",
            "Genuine Leather", "PU Leather", "Synthetic Leather", "Carbon Fiber",
            "Metal Aluminum", "Aluminum Alloy", "Alloy Metal", "Polycarbonate",
            "Silicone", "Leather", "Metal", "Glass", "TPU", "PC"
        ]
        mat_pattern = r"\b(?:" + "|".join(re.escape(m) for m in sorted(materials, key=len, reverse=True)) + r")\b"
        self.material_regex = re.compile(mat_pattern, re.IGNORECASE)

        # Color & key attributes
        color_attrs = [
            "Crystal Clear", "Clear Transparent", "Matte Black", "Space Gray",
            "Rose Gold", "Midnight Blue", "Emerald Green", "Ultra Thin",
            "Super Slim", "Heavy Duty", "Shockproof", "Anti Scratch",
            "Anti-Drop", "Clear", "Black", "White", "Blue", "Red", "Green",
            "Purple", "Pink", "Gold", "Silver", "Yellow", "Orange"
        ]
        attrs_pattern = r"\b(?:" + "|".join(re.escape(a) for a in sorted(color_attrs, key=len, reverse=True)) + r")\b"
        self.color_attr_regex = re.compile(attrs_pattern, re.IGNORECASE)

        # Technical specs (extended taxonomy only): a number with a unit, an
        # ingress rating or a wireless-standard version. Single-letter / word-like
        # units (in, A, m, g, K, V, W) must be attached to the number ("20W",
        # not "2 in 1" / "Pack of 2 A Batteries"), and "<n>in" must not be
        # followed by "-<digit>" ("2in-1").
        units = (r"mAh|Wh|kW|GB|TB|MB|Hz|kHz|MHz|GHz|mm|cm|inch(?:es)?|ft|feet|oz|lbs?|kg"
                 r"|Mbps|Gbps|dB|nits|°C|°F")
        attached_units = r"W|V|A|m|g|K|in(?!-\d)"
        self.spec_regex = re.compile(
            r"(?<![\w.])\d+(?:[.,]\d+)?\s?(?:-\s?)?(?:" + units + r")(?![\w])"
            r"|(?<![\w.])\d+(?:[.,]\d+)?(?:" + attached_units + r")(?![\w])"
            r"|\d+(?:\.\d+)?(?:\s?\"|\s?-inch)"
            r"|\bIP[4-6X][0-9X]\b"
            r"|\b(?:Bluetooth|BT|Wi-?Fi|PD|QC|USB)\s?\d(?:\.\d)?\b",
            re.IGNORECASE,
        )

    def extract_spans(self, text: str, brand_hint: Optional[str] = None) -> List[Tuple[int, int, str]]:
        """Extract candidate entity spans from text and resolve overlapping spans."""
        raw_spans: List[Tuple[int, int, str, int]] = []  # (start, end, label, priority)

        # 1. Check brand hint from metadata
        if brand_hint and brand_hint.strip() and brand_hint != "\\N":
            bh = brand_hint.strip()
            # Match exact brand hint
            for match in re.finditer(r"\b" + re.escape(bh) + r"\b", text, re.IGNORECASE):
                raw_spans.append((match.start(), match.end(), self.taxonomy.BRAND, 10))
            # Also match cleaned core brand (e.g. 'BoxWave Corporation' -> 'BoxWave')
            core_bh = re.sub(
                r"\b(Corporation|Corp\.?|Inc\.?|LLC|Direct|Store|Official|US|EU|Tech)\b",
                "",
                bh,
                flags=re.IGNORECASE,
            ).strip()
            if core_bh and core_bh.lower() != bh.lower() and len(core_bh) >= 3:
                for match in re.finditer(r"\b" + re.escape(core_bh) + r"\b", text, re.IGNORECASE):
                    raw_spans.append((match.start(), match.end(), self.taxonomy.BRAND, 10))

        # 2. Match known brands
        for match in self.brand_regex.finditer(text):
            raw_spans.append((match.start(), match.end(), self.taxonomy.BRAND, 9))

        # 3. Match devices
        for match in self.device_regex.finditer(text):
            raw_spans.append((match.start(), match.end(), self.taxonomy.COMPATIBLE_DEVICE, 8))

        # 4. Match product types
        for match in self.product_type_regex.finditer(text):
            raw_spans.append((match.start(), match.end(), self.taxonomy.PRODUCT_TYPE, 7))

        # 5. Match materials
        for match in self.material_regex.finditer(text):
            raw_spans.append((match.start(), match.end(), self.taxonomy.MATERIAL, 6))

        # 6. Match color & attributes
        for match in self.color_attr_regex.finditer(text):
            raw_spans.append((match.start(), match.end(), self.taxonomy.COLOR_ATTR, 5))

        # 7. Technical specs (extended taxonomy only)
        if getattr(self.taxonomy, "extended", False):
            for match in self.spec_regex.finditer(text):
                raw_spans.append((match.start(), match.end(), self.taxonomy.TECH_SPEC, 4))

        return self._resolve_overlaps(raw_spans)

    def _resolve_overlaps(self, raw_spans: List[Tuple[int, int, str, int]]) -> List[Tuple[int, int, str]]:
        """Resolve overlapping entity spans based on length, priority, and starting offset."""
        if not raw_spans:
            return []

        # Sort by length descending (longer specific spans win), priority descending, start ascending
        raw_spans.sort(key=lambda x: (-(x[1] - x[0]), -x[3], x[0]))

        resolved: List[Tuple[int, int, str]] = []
        occupied: List[Tuple[int, int]] = []

        for start, end, label, _ in raw_spans:
            # Check overlap with already accepted spans
            overlaps = False
            for o_start, o_end in occupied:
                if max(start, o_start) < min(end, o_end):
                    overlaps = True
                    break
            if not overlaps:
                occupied.append((start, end))
                resolved.append((start, end, label))

        # Sort resolved spans chronologically
        resolved.sort(key=lambda x: x[0])
        return resolved

    def annotate_record(
        self, record: ProductRecord, text_field: Optional[str] = None
    ) -> Optional[Dict[str, Union[str, Dict]]]:
        """Generate silver annotation dictionary for a single product record.

        ``text_field`` ("title" | "full", default ``config.text_field``) picks the
        text: the title, or title | features | description.
        """
        text_field = text_field or getattr(self.config, "text_field", "title")
        text = (record.full_text if text_field == "full" else record.title).strip()
        if not text:
            return None

        spans = self.extract_spans(text, brand_hint=record.brand)
        if not spans:
            return None

        return {
            "text": text,
            "entities": [(start, end, label) for start, end, label in spans],
            "metadata": {
                "parent_asin": record.parent_asin,
                "brand": record.brand,
                "category": record.main_category,
            },
        }

    def create_spacy_doc(self, text: str, entities: List[Tuple[int, int, str]]) -> Optional[Doc]:
        """Create a valid spaCy Doc object with entity spans aligned to token boundaries."""
        doc = self.nlp.make_doc(text)
        ents = []
        for start, end, label in entities:
            span = doc.char_span(start, end, label=label, alignment_mode="contract")
            if span is None:
                span = doc.char_span(start, end, label=label, alignment_mode="expand")
            if span is not None:
                ents.append(span)
        # Filter overlapping spans safely
        filtered_ents = spacy.util.filter_spans(ents)
        doc.ents = filtered_ents
        return doc

    def generate_silver_dataset(
        self,
        loader: AmazonProductsLoader,
        limit: int = 5000,
        output_dir: Optional[Union[str, Path]] = None,
        text_field: Optional[str] = None,
    ) -> Dict[str, Union[DocBin, List[Dict]]]:
        """Generate train, val, and test DocBins and save to disk."""
        import random
        out_path = Path(output_dir or self.config.output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        records = list(loader.stream_records(limit=limit, load_embeddings=False))
        annotated_examples: List[Dict] = []

        for r in records:
            ann = self.annotate_record(r, text_field=text_field)
            if ann and ann["entities"]:
                annotated_examples.append(ann)

        n_total = len(annotated_examples)
        logger.info(f"Generated {n_total} silver annotations from {len(records)} product records.")

        if n_total == 0:
            raise ValueError("No valid annotations could be generated from the dataset.")

        # Shuffle annotated examples with configured random seed before splitting to prevent distribution skew
        rng = random.Random(self.config.random_seed)
        rng.shuffle(annotated_examples)

        # Split into train, val, test
        n_train = int(n_total * self.config.train_split)
        n_val = int(n_total * self.config.val_split)

        train_data = annotated_examples[:n_train]
        val_data = annotated_examples[n_train : n_train + n_val]
        test_data = annotated_examples[n_train + n_val :]

        train_bin = DocBin()
        val_bin = DocBin()
        test_bin = DocBin()

        for d in train_data:
            doc = self.create_spacy_doc(d["text"], d["entities"])
            if doc:
                train_bin.add(doc)

        for d in val_data:
            doc = self.create_spacy_doc(d["text"], d["entities"])
            if doc:
                val_bin.add(doc)

        for d in test_data:
            doc = self.create_spacy_doc(d["text"], d["entities"])
            if doc:
                test_bin.add(doc)

        # Save to disk
        train_bin.to_disk(out_path / "train.spacy")
        val_bin.to_disk(out_path / "dev.spacy")
        test_bin.to_disk(out_path / "test.spacy")

        # Also save raw json for inspection / active learning replay
        import json
        with open(out_path / "silver_annotations_train.json", "w", encoding="utf-8") as f:
            json.dump(train_data, f, indent=2)
        with open(out_path / "silver_annotations_dev.json", "w", encoding="utf-8") as f:
            json.dump(val_data, f, indent=2)
        with open(out_path / "silver_annotations_test.json", "w", encoding="utf-8") as f:
            json.dump(test_data, f, indent=2)

        return {
            "n_train": len(train_bin),
            "n_val": len(val_bin),
            "n_test": len(test_bin),
            "train_path": str(out_path / "train.spacy"),
            "val_path": str(out_path / "dev.spacy"),
            "test_path": str(out_path / "test.spacy"),
            "train_json": str(out_path / "silver_annotations_train.json"),
        }
