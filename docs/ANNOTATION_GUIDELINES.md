# Annotation guidelines — product-title NER

For human annotators in the Web Studio (`ecommerce-ner studio`) and for anyone
writing gold data. The LLM gold annotator (`scripts/llm_gold/annotate.py`,
`GUIDELINES`) follows exactly these rules. Keep the two in sync: human and LLM
labels are compared against each other, so a rule that exists in only one of
them shows up as disagreement.

## Labels

| Label | What it covers | Examples |
|---|---|---|
| `BRAND` | A company, brand or manufacturer name standing on its own: the seller's brand, or a third-party brand the product fits. Abbreviations count. | `Spigen`, `OtterBox` in "Fits OtterBox Case", `UA` |
| `PRODUCT_TYPE` | The noun phrase naming what kind of product it is. Use the maximal functional phrase, but leave out brand, material, colour/attribute and device words. Bundled parts that are themselves product kinds count. | `Phone Case`, `Screen Protector`, `Power Bank`, `Belt Clip`, `Ring Kickstand` |
| `COMPATIBLE_DEVICE` | A specific device model the product is for. Include the maker only when it is attached to the model. In lists, label each model separately, including elliptical ones. | `iPhone 14 Pro Max`, `Samsung Galaxy S23 Ultra`; "iPhone 12/12 Pro" → `iPhone 12`, `12 Pro` |
| `MATERIAL` | What the product is made of. | `TPU`, `Hard PC`, `Tempered Glass`, `PU Leather`, `Aluminum` |
| `COLOR_ATTR` | Colours and variant names; patterns and prints; transparency and finish; physical/protective properties. Slash- or comma-separated colours are separate spans. | `Rose Gold`, `Midnight`, `Floral Pattern`, `Clear`, `Matte`, `Slim`, `Shockproof` |
| `TECH_SPEC` *(extended taxonomy only)* | A number with a unit, an ingress rating, or a standard version. One span per value. | `24000mAh`, `20W`, `6.1 inch`, `41mm`, `IP68`, `Bluetooth 5.3` |

`TECH_SPEC` is opt-in: `EntityTaxonomy(extended=True)`, `bootstrap --extended-taxonomy`,
`annotate.py --taxonomy extended`. Under the default 5-label taxonomy, specs are
**not** labelled.

## Do not label

- Pack counts and quantities: "3 Pack", "2 Pcs".
- Specs under the 5-label taxonomy: "24000mAh", "20W", "6.1 inch", "41mm".
- Target users: "for Women", "Kids".
- Generic or marketing words: "Protective", "Premium", "Soft", "Sport", "Edition", "Full Body", "Cute", "Compatible", "Designed for".
- A bare "Hard". "Hard PC" and "Hard Plastic" are `MATERIAL`.
- Feature phrases: "Drop Protection", "Wireless Charging", "Card Slot".
- Model numbers, and product-line or series names: "Tough Armor", "Defender Series", "737".
- Generic device classes: "Phone", "Cell Phone", "Smartphone", "Tablet".

## Span rules

1. Spans cover the exact characters in the title. Never paraphrase or fix typos.
2. Spans never overlap, and they exclude surrounding punctuation and the words "for" / "with".
3. Label every mention, including repeats ("Black/Black" gives two spans).
4. The brand metadata shown in the Studio is a hint only. Label a brand only where it actually appears in the title.
5. A title with no entities is valid. Approve it with no spans; don't skip it.

## Studio actions

| Action | Use it when | Used for training? |
|---|---|---|
| **approved** | The model's suggested spans were already right. | yes |
| **corrected** | You changed the spans. | yes |
| **skipped** | You cannot decide (unclear title, foreign language, junk). | **no**: `annotations_to_docbin` and the Studio retrain drop skipped items |

On items from the triage review queue, the **LLM Judge Verdict** panel lists
the Judge's per-span verdicts: ✔ correct, ⇄ wrong label, ↔ wrong boundary,
✘ not an entity, ＋ missing. **Apply Judge fixes** loads the Judge's corrected
span set onto the canvas. The Judge is often wrong, so check every span before
saving.

## Agreement check (Phase 1 exit gate)

Before the gold set is trusted, 100 items are labelled twice, independently:

```bash
ecommerce-ner agreement-sample --split test --n 100 --output data_processed/agreement_queue.json
cp data_processed/agreement_queue.json data_processed/active_learning_queue.json   # load into the Studio
# the Studio shows these items with NO pre-annotations; after the second annotator labels them:
ecommerce-ner agreement --a data_processed/gold/gold_test.json --b data_processed/human_annotations.json --threshold 0.8
```

The command reports exact span F1 (overall and per label), the exact-document
match rate, and token-level Cohen's κ. The plan leaves the threshold open. As a
starting point, the two LLM passes agree at span F1 0.92 (`gold_report.json`,
`pass_agreement`). Record the threshold you agree on next to the result.
