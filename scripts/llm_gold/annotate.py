#!/usr/bin/env python3
"""LLM gold-annotation client for the e-commerce NER taxonomy.

Talks to an OpenAI-compatible llama.cpp server (see serve_llm.sbatch) and writes
one JSONL line per (record, pass) with the raw entity mentions the model
returned. Character offsets are NOT computed here -- finalize.py aligns the
mention strings to the title, merges passes and builds the gold splits.

Deliberately stdlib-only and Python 3.6 compatible so it runs unchanged on the
ada login node (python3 = 3.6.8) as well as a workstation.

    python annotate.py --input gold_inputs.jsonl --output raw_pass_a.jsonl \
        --server http://127.0.0.1:8090 --pass-name a --workers 32

Resumable: records already present in --output (for that pass) are skipped.
"""

import argparse
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

LABELS = ["BRAND", "PRODUCT_TYPE", "COMPATIBLE_DEVICE", "MATERIAL", "COLOR_ATTR"]

GUIDELINES = """You are an expert annotator building a GOLD named-entity dataset from Amazon product titles (mostly phone accessories and electronics).

Label every entity mention in the title with exactly one of these 5 labels:

BRAND - a company / brand / manufacturer name used on its own (the seller's brand, or a third-party brand the product fits, e.g. "Fits OtterBox Case" -> "OtterBox"). Brand abbreviations count ("UA"). NOT a brand when it is the first word of a device name (see COMPATIBLE_DEVICE). Product-line, series and model names are NOT labeled with any label ("Tough Armor", "Defender Series", "NeoFlex", "Ambassador", "Dualtek", "Cat Series", "737").

PRODUCT_TYPE - the noun phrase naming what kind of product something is: "Phone Case", "Screen Protector", "Wallet Case", "Power Bank", "Car Mount", "Charging Cable", "Holster", "Sport Band", "Replacement Strap". Use the maximal functional noun phrase ("Cell Phone Belt Holder Pouch Cover") but EXCLUDE brand, material, color/attribute and device words ("Clear Silicone Case" -> only "Case"; "iPhone Case" -> only "Case"; "Phone Case" stays whole because "Phone" is generic). Label every mention, including built-in or bundled parts that are themselves product kinds ("with Belt Clip" -> "Belt Clip"; "Kickstand", "Ring Holder", "Screen Protector"), without non-type modifiers ("Magnetic Ring Kickstand" -> "Ring Kickstand").

COMPATIBLE_DEVICE - a specific device model the product is for or fits: "iPhone 14 Pro Max", "Samsung Galaxy S23 Ultra", "Galaxy A54 5G", "Pixel 8", "iPad Air 5", "Apple Watch", "AirPods Pro 2". Include the device maker when it is directly attached ("Apple iPhone Xs Max", "Samsung Galaxy S22" are single spans). In lists, label each model separately, including elliptical ones: "iPhone 14, 14 Pro, 13" -> "iPhone 14", "14 Pro", "13"; "iPhone 12/12 Pro" -> "iPhone 12", "12 Pro". Do NOT include screen sizes, years or dimensions in parentheses, and do NOT label generic classes like "Phone", "Cell Phone", "Smartphone", "Tablet".

MATERIAL - what the product is made of: "TPU", "Hard PC", "Polycarbonate", "Silicone", "Tempered Glass", "PU Leather", "Genuine Leather", "Aluminum", "Carbon Fiber", "Nylon", "Stainless Steel".

COLOR_ATTR - colors and color/variant names ("Black", "Rose Gold", "Midnight", "Peony", "Stealth"), patterns and prints ("Floral Pattern", "Marble", "Flower" used as a pattern), transparency and finish ("Clear", "Transparent", "Matte", "Glitter", "Glossy"), and physical / protective properties ("Slim", "Thin", "Ultra-Thin", "Heavy Duty", "Rugged", "Shockproof", "Waterproof", "Anti Scratch", "Anti-Fingerprint"). Slash- or comma-separated colors are separate spans ("Black/Black/Stealth" -> "Black", "Black", "Stealth").

Do NOT label: quantities and pack counts ("3 Pack", "2 Pcs"), capacities and specs ("24000mAh", "20W", "6.1 inch", "41mm"), target users ("for Women", "Kids"), generic or marketing words ("Protective", "Premium", "Soft", "Sport", "Edition", "Full Body", "Cute", "Girly Design", "HD Graphics", "Bubble Free", "Easy Install", "Compatible", "Designed for"), a bare "Hard" (but "Hard PC" / "Hard Plastic" are MATERIAL), feature noun phrases ("Drop Protection", "Wireless Charging", "Card Slot"), model numbers.

Rules:
1. Copy each entity text EXACTLY as it appears in the title (same characters, casing, spacing and hyphens). Never paraphrase, normalize or fix typos.
2. List entities in the order they appear. If the same text appears twice, list it twice.
3. Spans must not overlap and must not include surrounding punctuation or the words "for" / "with".
4. The seller-brand metadata is a hint only: label it only where it (or an obvious variant) actually appears in the title. It is often absent from the title and sometimes wrong.
5. If there are no entities, return an empty list.

Answer with JSON only, using these short label codes: BRAND, TYPE (=PRODUCT_TYPE), DEVICE (=COMPATIBLE_DEVICE), MATERIAL, ATTR (=COLOR_ATTR).
{"e": [{"t": "<exact text>", "l": "<code>"}, ...]}"""

# (title, brand metadata, category, entities) -- hand-labelled per GUIDELINES.
FEW_SHOT = [
    (
        "Under Armour Phone Case | for Apple iPhone Xs Max | Under Armour UA Protect Handle-It Case with Rugged Design and Drop Protection - Black/Black/Stealth",
        "Under Armour", "Cell Phones & Accessories",
        [("Under Armour", "BRAND"), ("Phone Case", "PRODUCT_TYPE"), ("Apple iPhone Xs Max", "COMPATIBLE_DEVICE"),
         ("Under Armour", "BRAND"), ("UA", "BRAND"), ("Case", "PRODUCT_TYPE"), ("Rugged", "COLOR_ATTR"),
         ("Black", "COLOR_ATTR"), ("Black", "COLOR_ATTR"), ("Stealth", "COLOR_ATTR")],
    ),
    (
        "Sephonie Flower Case for iPhone 12/12 Pro (6.1\"), Floral Pattern Clear Slim Ultra-Thin Girly Design, Shockproof Protective Hard PC Back with Soft TPU Bumper Phone Cover for Girls and Women | Peony",
        "Sephonie", "Cell Phones & Accessories",
        [("Sephonie", "BRAND"), ("Flower", "COLOR_ATTR"), ("Case", "PRODUCT_TYPE"), ("iPhone 12", "COMPATIBLE_DEVICE"),
         ("12 Pro", "COMPATIBLE_DEVICE"), ("Floral Pattern", "COLOR_ATTR"), ("Clear", "COLOR_ATTR"), ("Slim", "COLOR_ATTR"),
         ("Ultra-Thin", "COLOR_ATTR"), ("Shockproof", "COLOR_ATTR"), ("Hard PC", "MATERIAL"), ("TPU", "MATERIAL"),
         ("Bumper", "PRODUCT_TYPE"), ("Phone Cover", "PRODUCT_TYPE"), ("Peony", "COLOR_ATTR")],
    ),
    (
        "Anker 737 Power Bank 24000mAh Portable Charger",
        "Anker", "All Electronics",
        [("Anker", "BRAND"), ("Power Bank", "PRODUCT_TYPE"), ("Portable Charger", "PRODUCT_TYPE")],
    ),
    (
        "Supershieldz (3 Pack) Designed for Samsung Galaxy S23 Ultra Tempered Glass Screen Protector, Anti Scratch, Bubble Free",
        "Supershieldz", "Cell Phones & Accessories",
        [("Supershieldz", "BRAND"), ("Samsung Galaxy S23 Ultra", "COMPATIBLE_DEVICE"), ("Tempered Glass", "MATERIAL"),
         ("Screen Protector", "PRODUCT_TYPE"), ("Anti Scratch", "COLOR_ATTR")],
    ),
    (
        "DeBin Holster for iPhone 14, 14 Pro, 13 Pro, 13, Galaxy S22, S21, Google 7, Belt Case with Belt Clip Cell Phone Belt Holder Pouch Cover (Fits Phone with Otterbox Case) Brown",
        "De-Bin", "Cell Phones & Accessories",
        [("DeBin", "BRAND"), ("Holster", "PRODUCT_TYPE"), ("iPhone 14", "COMPATIBLE_DEVICE"), ("14 Pro", "COMPATIBLE_DEVICE"),
         ("13 Pro", "COMPATIBLE_DEVICE"), ("13", "COMPATIBLE_DEVICE"), ("Galaxy S22", "COMPATIBLE_DEVICE"),
         ("S21", "COMPATIBLE_DEVICE"), ("Google 7", "COMPATIBLE_DEVICE"), ("Belt Case", "PRODUCT_TYPE"),
         ("Belt Clip", "PRODUCT_TYPE"), ("Cell Phone Belt Holder Pouch Cover", "PRODUCT_TYPE"), ("Otterbox", "BRAND"),
         ("Case", "PRODUCT_TYPE"), ("Brown", "COLOR_ATTR")],
    ),
    (
        "Car Phone Holder Mount, Magnetic Dashboard Cell Phone Holder for iPhone 15 Pro Max Samsung Galaxy S24, Black",
        "VICSEED", "Cell Phones & Accessories",
        [("Car Phone Holder Mount", "PRODUCT_TYPE"), ("Dashboard Cell Phone Holder", "PRODUCT_TYPE"),
         ("iPhone 15 Pro Max", "COMPATIBLE_DEVICE"), ("Samsung Galaxy S24", "COMPATIBLE_DEVICE"), ("Black", "COLOR_ATTR")],
    ),
    (
        "Silicone Sport Band Compatible with Apple Watch Band 41mm 40mm 38mm, Soft Waterproof Replacement Strap for iWatch Series 9 8 7 SE, Midnight",
        "\\N", "AMAZON FASHION",
        [("Silicone", "MATERIAL"), ("Sport Band", "PRODUCT_TYPE"), ("Apple Watch", "COMPATIBLE_DEVICE"),
         ("Band", "PRODUCT_TYPE"), ("Waterproof", "COLOR_ATTR"), ("Replacement Strap", "PRODUCT_TYPE"),
         ("iWatch Series 9", "COMPATIBLE_DEVICE"), ("8", "COMPATIBLE_DEVICE"), ("7", "COMPATIBLE_DEVICE"),
         ("SE", "COMPATIBLE_DEVICE"), ("Midnight", "COLOR_ATTR")],
    ),
    (
        "JETech Slim Fit Case for Google Pixel 8, Thin Phone Cover with Magnetic Ring Kickstand, Soft Protective Design (Dark Green)",
        "JETech", "Cell Phones & Accessories",
        [("JETech", "BRAND"), ("Slim", "COLOR_ATTR"), ("Case", "PRODUCT_TYPE"), ("Google Pixel 8", "COMPATIBLE_DEVICE"),
         ("Thin", "COLOR_ATTR"), ("Phone Cover", "PRODUCT_TYPE"), ("Ring Kickstand", "PRODUCT_TYPE"),
         ("Dark Green", "COLOR_ATTR")],
    ),
    (
        "Pelican Ambassador Case for iPhone 13 (Clear/White with Rose Gold Button) - Spigen NeoFlex Screen Protector Included",
        "Pelican", "Cell Phones & Accessories",
        [("Pelican", "BRAND"), ("Case", "PRODUCT_TYPE"), ("iPhone 13", "COMPATIBLE_DEVICE"), ("Clear", "COLOR_ATTR"),
         ("White", "COLOR_ATTR"), ("Rose Gold", "COLOR_ATTR"), ("Spigen", "BRAND"), ("Screen Protector", "PRODUCT_TYPE")],
    ),
]

# Short label codes in the model's output: about half the generated tokens of
# {"text": ..., "label": "COMPATIBLE_DEVICE"} and decode is the bottleneck.
CODES = {"BRAND": "BRAND", "PRODUCT_TYPE": "TYPE", "COMPATIBLE_DEVICE": "DEVICE",
         "MATERIAL": "MATERIAL", "COLOR_ATTR": "ATTR"}
CODE_TO_LABEL = {v: k for k, v in CODES.items()}

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "e": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "t": {"type": "string", "minLength": 1},
                    "l": {"type": "string", "enum": list(CODE_TO_LABEL)},
                },
                "required": ["t", "l"],
            },
        }
    },
    "required": ["e"],
}


# --- Extended taxonomy (opt-in, --taxonomy extended): adds TECH_SPEC ---------
SPEC_GUIDELINE = """
TECH_SPEC - a technical specification: a number with a unit ("24000mAh", "20W", "65 W", "6.1 inch", "6.7\"", "41mm", "256GB", "120Hz"), an ingress rating ("IP68") or a standard version ("Bluetooth 5.3", "PD 3.0", "USB 3.2"). One span per value ("41mm 40mm 38mm" -> "41mm", "40mm", "38mm"). Pack counts and quantities are still NOT labelled."""

# Spec mentions per few-shot title (by title prefix) for the extended taxonomy.
EXTENDED_SHOT_SPECS = {
    "Anker 737": ["24000mAh"],
    "Silicone Sport Band": ["41mm", "40mm", "38mm"],
    "Sephonie Flower Case": ['6.1"'],
}


def labels_for(taxonomy):
    return LABELS + (["TECH_SPEC"] if taxonomy == "extended" else [])


def codes_for(taxonomy):
    codes = dict(CODES)
    if taxonomy == "extended":
        codes["TECH_SPEC"] = "SPEC"
    return codes


def guidelines_for(taxonomy):
    if taxonomy != "extended":
        return GUIDELINES
    text = GUIDELINES.replace("with exactly one of these 5 labels", "with exactly one of these 6 labels")
    text = text.replace("capacities and specs (\"24000mAh\", \"20W\", \"6.1 inch\", \"41mm\"), ", "")
    text = text.replace("\n\nDo NOT label:", SPEC_GUIDELINE + "\n\nDo NOT label:", 1)
    text = text.replace("ATTR (=COLOR_ATTR).", "ATTR (=COLOR_ATTR), SPEC (=TECH_SPEC).")
    return text


def few_shot_for(taxonomy):
    if taxonomy != "extended":
        return list(FEW_SHOT)
    out = []
    for title, brand, cat, ents in FEW_SHOT:
        specs = next((v for k, v in EXTENDED_SHOT_SPECS.items() if title.startswith(k)), [])
        if specs:
            # The base entities are already in reading order: place them
            # sequentially, then put each spec at its first free occurrence.
            placed, cur = [], 0
            for t, l in ents:
                i = title.find(t, cur)
                i = title.find(t) if i < 0 else i
                placed.append((i, t, l))
                cur = i + len(t)
            for sp in specs:
                i = title.find(sp)
                while i >= 0 and any(i < j + len(u) and j < i + len(sp) for j, u, _ in placed):
                    i = title.find(sp, i + 1)
                placed.append((i, sp, "TECH_SPEC"))
            ents = [(t, l) for _, t, l in sorted(placed, key=lambda x: x[0])]
        out.append((title, brand, cat, ents))
    return out


def response_schema_for(taxonomy):
    schema = json.loads(json.dumps(RESPONSE_SCHEMA))
    schema["properties"]["e"]["items"]["properties"]["l"]["enum"] = list(codes_for(taxonomy).values())
    return schema


def user_message(title, brand, category):
    brand = brand if brand and brand != "\\N" else "(none)"
    category = category if category and category != "\\N" else "(unknown)"
    return "Title: {}\nSeller brand (metadata): {}\nCategory: {}".format(title, brand, category)


def build_messages(record, pass_name, taxonomy="base"):
    shots = few_shot_for(taxonomy)
    codes = codes_for(taxonomy)
    if pass_name == "b":
        # Second opinion: same guidelines, reversed demonstration order. Disagreement
        # between passes is what finalize.py flags for human review.
        shots.reverse()
    messages = [{"role": "system", "content": guidelines_for(taxonomy)}]
    for title, brand, cat, ents in shots:
        messages.append({"role": "user", "content": user_message(title, brand, cat)})
        answer = {"e": [{"t": t, "l": codes[l]} for t, l in ents]}
        messages.append({"role": "assistant", "content": json.dumps(answer, ensure_ascii=False, separators=(",", ":"))})
    messages.append({"role": "user", "content": user_message(
        record["text"], record.get("brand_hint"), record.get("category"))})
    return messages


def call_llm(server, model, messages, timeout, max_tokens, taxonomy="base"):
    body = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "cache_prompt": True,
        "chat_template_kwargs": {"enable_thinking": False},
        "response_format": {"type": "json_schema",
                            "json_schema": {"name": "ner", "schema": response_schema_for(taxonomy)}},
    }
    req = urllib.request.Request(
        server.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def annotate_one(record, args):
    taxonomy = getattr(args, "taxonomy", "base")
    code_to_label = {v: k for k, v in codes_for(taxonomy).items()}
    messages = build_messages(record, args.pass_name, taxonomy)
    last_err = None
    for attempt in range(args.retries + 1):
        t0 = time.time()
        try:
            resp = call_llm(args.server, args.model, messages, args.timeout, args.max_tokens, taxonomy)
            content = resp["choices"][0]["message"]["content"]
            finish = resp["choices"][0].get("finish_reason")
            entities = json.loads(content)["e"]
            return {
                "id": record["id"], "pass": args.pass_name, "text": record["text"],
                "entities": [{"text": e["t"], "label": code_to_label[e["l"]]} for e in entities],
                "finish_reason": finish, "latency_s": round(time.time() - t0, 3),
                "usage": resp.get("usage"), "model": resp.get("model"), "error": None,
            }
        except (urllib.error.URLError, OSError, ValueError, KeyError) as e:
            last_err = "{}: {}".format(type(e).__name__, e)
            time.sleep(min(2 ** attempt, 30))
    return {"id": record["id"], "pass": args.pass_name, "text": record["text"],
            "entities": None, "error": last_err}


def load_done(path, pass_name):
    done = set()
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if row.get("pass") == pass_name and row.get("error") is None:
                    done.add(row["id"])
    except IOError:
        pass
    return done


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True, help="JSONL of {id, text, brand_hint, category}")
    p.add_argument("--output", required=True, help="JSONL to append results to")
    p.add_argument("--server", default="http://127.0.0.1:8090")
    p.add_argument("--model", default="qwen3.6-35b-a3b")
    p.add_argument("--pass-name", default="a", choices=["a", "b"])
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--limit", type=int, default=0, help="only the first N input records (0 = all)")
    p.add_argument("--timeout", type=float, default=300.0)
    p.add_argument("--max-tokens", type=int, default=768)
    p.add_argument("--retries", type=int, default=3)
    p.add_argument("--taxonomy", default="base", choices=["base", "extended"],
                   help="extended adds TECH_SPEC (see SPEC_GUIDELINE)")
    args = p.parse_args()

    with open(args.input, encoding="utf-8") as f:
        records = [json.loads(l) for l in f if l.strip()]
    if args.limit:
        records = records[:args.limit]
    done = load_done(args.output, args.pass_name)
    todo = [r for r in records if r["id"] not in done]
    print("pass={} total={} done={} todo={}".format(args.pass_name, len(records), len(done), len(todo)), flush=True)

    lock = threading.Lock()
    t_start = time.time()
    n_ok = n_err = 0
    with open(args.output, "a", encoding="utf-8") as out, ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(annotate_one, r, args) for r in todo]
        for i, fut in enumerate(as_completed(futures), 1):
            row = fut.result()
            with lock:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
            if row["error"]:
                n_err += 1
            else:
                n_ok += 1
            if i % 100 == 0 or i == len(todo):
                rate = i / max(time.time() - t_start, 1e-6)
                print("  {}/{}  ok={} err={}  {:.2f} rec/s  eta {:.1f} min".format(
                    i, len(todo), n_ok, n_err, rate, (len(todo) - i) / max(rate, 1e-6) / 60), flush=True)
    return 1 if n_err else 0


if __name__ == "__main__":
    sys.exit(main())
