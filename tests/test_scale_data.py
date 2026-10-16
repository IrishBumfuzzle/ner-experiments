"""Fetch / dedupe / strata / splits for the BADGE-at-scale study (no network)."""

import json

import pytest

from ecommerce_ner.scale_data import (
    OTHER_STRATUM, UNCATEGORISED, assert_disjoint, assign_strata, dedupe_exact, load_split, make_splits,
    normalise_title, parse_meta_line, read_slim, stream_metadata, sub_category, sub_category_l3, write_splits,
)


def _line(asin, title, cats, **kw):
    d = {"parent_asin": asin, "title": title, "store": "S", "main_category": "Cell Phones & Accessories",
         "categories": cats, "rating_number": 3}
    d.update(kw)
    return json.dumps(d)


def test_parse_meta_line_variants():
    row = parse_meta_line(_line("A1", "A nice phone case",
                                ["Cell Phones & Accessories", "Cases, Holsters & Sleeves", "Basic Cases"]))
    assert row["subcategory_raw"] == "Cases, Holsters & Sleeves"
    assert row["store"] == "S" and row["rating_number"] == 3
    for cats in (["Cell Phones & Accessories"], None, "", "a string", [], ["x", ""], ["x", None]):
        assert parse_meta_line(_line("A1", "A nice phone case", cats))["subcategory_raw"] == UNCATEGORISED
    assert parse_meta_line(_line("A1", "abc", [])) is None          # shorter than min_title_len
    assert parse_meta_line("{not json") is None
    assert parse_meta_line(json.dumps({"title": "A nice title"})) is None   # no asin
    assert parse_meta_line(_line("A1", "A nice title", [], rating_number=None))["rating_number"] is None


def test_dedupe_prefers_existing():
    rows = [
        {"parent_asin": "N1", "title": "Same  Title"},
        {"parent_asin": "E1", "title": "same title"},
        {"parent_asin": "N2", "title": "Other title"},
        {"parent_asin": "N2", "title": "repeated asin different title"},
        {"parent_asin": "N3", "title": "other TITLE"},
    ]
    out, dropped = dedupe_exact(rows, prefer={"E1"})
    assert [r["parent_asin"] for r in out] == ["E1", "N2"]
    assert dropped == 3
    out2, _ = dedupe_exact(rows)  # without preference the first occurrence wins
    assert [r["parent_asin"] for r in out2] == ["N1", "N2"]


def test_assign_strata_merges_rare():
    rows = ([{"categories": ["m", "Big"]}] * 5 + [{"categories": ["m", "Tiny"]}] * 2 +
            [{"categories": ["m"]}] * 1 + [{"categories": None}])
    counts = assign_strata(rows, min_stratum=3)
    assert counts == {"Big": 5, UNCATEGORISED: 2, OTHER_STRATUM: 2}
    assert {r["stratum"] for r in rows[5:7]} == {OTHER_STRATUM}



def test_sub_category_l3():
    assert sub_category_l3(["m", "Cases", "Basic Cases"]) == "Cases > Basic Cases"
    assert sub_category_l3(["m", "iPhone Accessories"]) == "iPhone Accessories"      # path stops at level 2
    for cats in (["m", "Cases", ""], ["m", "Cases", None]):
        assert sub_category_l3(cats) == "Cases"
    for cats in (None, [], ["m"], ["m", "", "x"]):
        assert sub_category_l3(cats) == UNCATEGORISED


def test_assign_strata_level3_falls_back_and_nests():
    rows = ([{"categories": ["m", "Cases", "Basic"]}] * 5 + [{"categories": ["m", "Cases", "Flip"]}] * 3 +
            [{"categories": ["m", "Cases", "Rare"]}] * 1 + [{"categories": ["m", "Cases"]}] * 2 +   # -> "Cases"
            [{"categories": ["m", "Acc", "Rare2"]}] * 1 + [{"categories": ["m", "Acc"]}] * 1 +       # -> "Acc", rare -> other
            [{"categories": None}] * 2)
    counts = assign_strata(rows, min_stratum=3, level=3)
    assert counts == {"Cases > Basic": 5, "Cases > Flip": 3, "Cases": 3, OTHER_STRATUM: 2, UNCATEGORISED: 2}
    assert [r["subcat_l2"] for r in rows[:11]] == ["Cases"] * 11
    assert {r["subcat_l2"] for r in rows[11:13]} == {OTHER_STRATUM}          # "Acc" has only 2 titles
    assert all(r["stratum"] == r["subcat_l3"] for r in rows)
    for r in rows:                                                            # level 3 nests in level 2
        if r["subcat_l3"] not in (OTHER_STRATUM, UNCATEGORISED):
            assert r["subcat_l3"].split(" > ")[0] == r["subcat_l2"]
    assign_strata(rows, min_stratum=3, level=2)
    assert all(r["stratum"] == r["subcat_l2"] for r in rows) and rows[0]["subcat_l3"] == "Cases > Basic"
    with pytest.raises(ValueError):
        assign_strata(rows, min_stratum=3, level=1)


def test_manifest_counts_level2_when_recorded():
    rows = [{"parent_asin": f"X{i}", "title": f"t {i}", "categories": ["m", "Cases", "Basic" if i % 2 else "Flip"]}
            for i in range(40)]
    assign_strata(rows, min_stratum=5, level=3)
    sp = make_splits(rows, set(), seed=0, test_per_stratum=4, dev_size=4, pool_new=100)
    assert sp.manifest["test_by_stratum"] == {"Cases > Basic": 4, "Cases > Flip": 4}
    assert sp.manifest["test_by_subcat_l2"] == {"Cases": 8}


def _rows(n_per=(300, 200, 150, 40), n_uncat=60):
    rows, i = [], 0
    for s, n in zip("ABCD", n_per):
        for _ in range(n):
            rows.append({"parent_asin": f"X{i}", "title": f"title number {i} for {s}", "stratum": s,
                         "categories": ["m", s]})
            i += 1
    for _ in range(n_uncat):
        rows.append({"parent_asin": f"X{i}", "title": f"title number {i} plain", "stratum": UNCATEGORISED,
                     "categories": []})
        i += 1
    return rows


def test_make_splits_disjoint_and_stratified():
    rows = _rows()
    existing = {r["parent_asin"] for r in rows[::5]}
    sp = make_splits(rows, existing, seed=1, test_per_stratum=20, dev_size=100, pool_new=250)
    counts = sp.manifest["test_by_stratum"]
    assert counts == {"A": 20, "B": 20, "C": 20, "D": 20, UNCATEGORISED: 20}
    assert len(sp.test) == 100 and len(sp.dev) == 100
    assert_disjoint(sp)
    held = {r["parent_asin"] for r in sp.test + sp.dev}
    pool_asins = {r["parent_asin"] for r in sp.pool}
    assert not held & pool_asins
    assert (existing - held) <= pool_asins          # every existing title not held out stays in the pool
    assert sp.manifest["n_pool_new"] == 250 and len(sp.pool) == sp.manifest["n_pool_existing"] + 250
    assert sp.manifest["seed"] == 1 and sp.manifest["n_input_rows"] == len(rows)
    assert all(r["split"] == "pool" for r in sp.pool)
    again = make_splits(rows, existing, seed=1, test_per_stratum=20, dev_size=100, pool_new=250)
    assert [r["parent_asin"] for r in again.pool] == [r["parent_asin"] for r in sp.pool]
    other = make_splits(rows, existing, seed=2, test_per_stratum=20, dev_size=100, pool_new=250)
    assert [r["parent_asin"] for r in other.test] != [r["parent_asin"] for r in sp.test]


def test_make_splits_small_stratum_and_validation(tmp_path):
    rows = _rows(n_per=(100, 5), n_uncat=0)
    sp = make_splits(rows, set(), seed=0, test_per_stratum=20, dev_size=10, pool_new=10_000)
    assert sp.manifest["test_by_stratum"] == {"A": 20, "B": 5}
    write_splits(sp, tmp_path / "s")
    assert [r["parent_asin"] for r in load_split(tmp_path / "s", "test")] == [r["parent_asin"] for r in sp.test]
    assert json.loads((tmp_path / "s" / "manifest.json").read_text())["n_test"] == 25
    dup = rows + [dict(rows[0], parent_asin="Z", title=rows[0]["title"].upper())]
    with pytest.raises(ValueError, match="deduplicated"):
        make_splits(dup, set())
    with pytest.raises(ValueError, match="stratum"):
        make_splits([{"parent_asin": "a", "title": "some title"}], set())


def test_normalise_title():
    assert normalise_title("  A\tB   C ") == "a b c"


def test_stream_metadata_local_and_resume(tmp_path):
    lines = [_line(f"A{i}", f"A fine title {i}", ["m", f"S{i % 2}"]) for i in range(10)]
    lines[3] = "{broken"
    lines[6] = _line("A6", "ab", [])
    src = tmp_path / "raw.jsonl"
    src.write_text("\n".join(lines) + "\n", encoding="utf-8")

    clean = tmp_path / "clean.jsonl"
    stats = stream_metadata(src, clean)
    assert stats["lines"] == 10 and stats["kept"] == 8 and stats["dropped_bad"] == 1 and stats["dropped_short"] == 1
    assert [r["parent_asin"] for r in read_slim(clean)] == [f"A{i}" for i in (0, 1, 2, 4, 5, 7, 8, 9)]
    assert stream_metadata(src, clean)["kept"] == 8        # a finished fetch is a no-op

    # a run killed after 4 lines, with half a row written beyond the saved state
    part = tmp_path / "part.jsonl"
    stream_metadata(src, part)
    first4 = "\n".join(lines[:4]).encode() + b"\n"
    rows_before = [json.dumps(parse_meta_line(l), ensure_ascii=False) + "\n" for l in lines[:3]]
    part.write_text("".join(rows_before) + '{"parent_asin": "A4", "ti', encoding="utf-8")
    state = {"offset": len(first4), "out_bytes": len("".join(rows_before).encode()), "lines": 4, "kept": 3,
             "dropped_short": 0, "dropped_bad": 1, "done": False}
    (tmp_path / "part.jsonl.state.json").write_text(json.dumps(state))
    stats = stream_metadata(src, part)
    assert read_slim(part) == read_slim(clean)
    assert stats["kept"] == 8 and stats["lines"] == 10
