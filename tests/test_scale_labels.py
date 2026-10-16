"""9B labelling driver (stdlib, injectable server call) and label finalisation. No network."""

import importlib.util
import json
import sys
import threading
from pathlib import Path

import pytest

from ecommerce_ner import scale_labels as sl

_DRIVER = Path(__file__).resolve().parents[1] / "scripts" / "llm_gold" / "label_at_scale.py"
_spec = importlib.util.spec_from_file_location("label_at_scale", _DRIVER)
las = importlib.util.module_from_spec(_spec)
sys.modules["label_at_scale"] = las
_spec.loader.exec_module(las)


def _resp(entities, finish="stop"):
    return {"choices": [{"message": {"content": json.dumps({"e": entities})}, "finish_reason": finish}],
            "usage": {"completion_tokens": 3}}


def _ok(rec):
    """A server answer that marks the first word of the title as a BRAND."""
    return _resp([{"t": rec["text"].split()[0], "l": "BRAND"}])


def _records(n):
    return [{"id": f"A{i}", "text": f"Brand{i} nice case {i}", "brand_hint": "x", "category": "c"} for i in range(n)]


def _rows(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def test_parse_response_rejects_garbage():
    assert las.parse_response(_resp([]))[0] == []                      # a valid empty answer
    assert las.parse_response(_resp([{"t": "Anker", "l": "BRAND"}]))[0] == [{"text": "Anker", "label": "BRAND"}]
    bad = [
        {"choices": [{"message": {"content": "<html>502</html>"}, "finish_reason": "stop"}]},
        {"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}]},
        {"choices": [{"message": {"content": '{"e": [{"t": "x", "l": "NOPE"}]}'}, "finish_reason": "stop"}]},
        {"choices": [{"message": {"content": '{"e": [{"t": "", "l": "BRAND"}]}'}, "finish_reason": "stop"}]},
        _resp([{"t": "Anker", "l": "BRAND"}], finish="length"),
        {"error": "overloaded"},
        {"choices": []},
    ]
    for resp in bad:
        with pytest.raises(las.BadResponse):
            las.parse_response(resp)


def test_prompt_version_is_stable():
    assert las.prompt_version() == las.prompt_version()
    assert las.prompt_version().startswith("v1-")


def test_driver_records_failures_not_empty(tmp_path):
    recs = _records(6)

    def call(server, rec):
        if rec["id"] == "A2":
            return {"choices": [{"message": {"content": "garbage"}, "finish_reason": "stop"}]}
        return _ok(rec)

    out = tmp_path / "labels.jsonl"
    stats = las.run_labelling(recs, out, ["s1"], workers_per_server=2, retries=1, retry_sleep=0, call=call,
                              log=lambda *_: None)
    rows = {r["id"]: r for r in _rows(out)}
    assert rows["A2"]["entities"] is None and "BadResponse" in rows["A2"]["error"]
    assert all(rows[f"A{i}"]["error"] is None and rows[f"A{i}"]["entities"] for i in (0, 1, 3, 4, 5))
    assert stats["ok"] == 5 and stats["failed"] == 1 and las.exit_code(stats) == 1
    labels, n_failed = sl.load_labels(out)
    assert "A2" not in labels and n_failed == 1


def test_driver_aborts_when_all_servers_die(tmp_path):
    recs = _records(40)

    def call(server, rec):
        raise ConnectionRefusedError("server is down")

    out = tmp_path / "labels.jsonl"
    stats = las.run_labelling(recs, out, ["s1", "s2"], workers_per_server=2, max_consecutive_errors=3, retries=5,
                              retry_sleep=0, call=call, log=lambda *_: None)
    assert stats["aborted"] and set(stats["retired_servers"]) == {"s1", "s2"}
    assert las.exit_code(stats) == 2
    rows = _rows(out) if out.exists() else []
    assert not [r for r in rows if r["entities"] == []]          # never zero entities
    assert len(rows) < len(recs)                                   # un-attempted titles get no row at all


def test_driver_resume_skips_done_and_retries_failures(tmp_path):
    recs = _records(5)
    out = tmp_path / "labels.jsonl"
    seen = []

    def flaky(server, rec):
        seen.append(rec["id"])
        if rec["id"] == "A1":
            raise OSError("boom")
        return _ok(rec)

    las.run_labelling(recs, out, ["s"], workers_per_server=1, retries=0, retry_sleep=0, call=flaky, log=lambda *_: None)
    with open(out, "a") as f:
        f.write('{"id": "torn')                                  # a torn last line from a killed run
    seen.clear()
    stats = las.run_labelling(recs, out, ["s"], workers_per_server=1, retries=0, retry_sleep=0,
                              call=lambda s, r: (seen.append(r["id"]), _ok(r))[1], log=lambda *_: None)
    assert seen == ["A1"] and stats["skipped_done"] == 4 and las.exit_code(stats) == 0
    labels, n_failed = sl.load_labels(out)
    assert set(labels) == {f"A{i}" for i in range(5)} and n_failed == 0


def test_multi_server_split_and_dying_server_hands_over(tmp_path):
    recs = _records(60)
    served = {"s1": 0, "s2": 0}
    s2_errors = [0]
    lock = threading.Lock()
    s2_retired = threading.Event()

    def call(server, rec):
        # s1 waits until s2 has hit max_consecutive_errors, so s1 cannot drain the
        # queue (under CPU load) before s2 is retired; the timeout avoids a hang.
        if server == "s1":
            s2_retired.wait(timeout=10)
        with lock:
            if server == "s2" and served["s2"] >= 10:
                s2_errors[0] += 1
                if s2_errors[0] >= 3:
                    s2_retired.set()
                raise ConnectionResetError("s2 died")
            served[server] += 1
        return _ok(rec)

    out = tmp_path / "labels.jsonl"
    stats = las.run_labelling(recs, out, ["s1", "s2"], workers_per_server=2, max_consecutive_errors=3, retries=3,
                              retry_sleep=0, call=call, log=lambda *_: None)
    assert stats["ok"] == 60 and stats["failed"] == 0 and not stats["aborted"]
    assert stats["retired_servers"] == ["s2"] and las.exit_code(stats) == 0
    assert stats["per_server"]["s2"] == 10 and stats["per_server"]["s1"] == 50
    assert len({r["id"] for r in _rows(out)}) == 60


def test_finalize_alignment_and_schema(tmp_path):
    inputs = [
        {"id": "A", "text": "Anker Power Bank for iPhone 15 Black", "brand_hint": "Anker", "category": "Cell",
         "split": "test", "stratum": "Chargers"},
        {"id": "B", "text": "Plain thing", "brand_hint": "", "category": "Cell", "split": "pool", "stratum": "other"},
        {"id": "C", "text": "No label yet", "brand_hint": "", "category": "Cell", "split": "pool", "stratum": "other"},
    ]
    raw = {
        "A": {"id": "A", "model": "qwen3.5-9b", "prompt_version": "v1-x", "finish_reason": "stop",
              "entities": [{"text": "Anker", "label": "BRAND"}, {"text": "Power Bank", "label": "PRODUCT_TYPE"},
                           {"text": "iPhone 15", "label": "COMPATIBLE_DEVICE"}, {"text": "Hallucinated", "label": "BRAND"}]},
        "B": {"id": "B", "model": "qwen3.5-9b", "prompt_version": "v1-x", "finish_reason": "stop", "entities": []},
    }
    rows, report = sl.finalize_labels(inputs, raw, n_failed=0)
    a = next(r for r in rows if r["parent_asin"] == "A")
    assert a["entities"] == [[0, 5, "BRAND"], [6, 16, "PRODUCT_TYPE"], [21, 30, "COMPATIBLE_DEVICE"]]
    assert a["annotator"] == "qwen3.5-9b" and a["prompt_version"] == "v1-x" and a["action"] == "llm_gold"
    assert a["subcategory"] == "Chargers" and a["split"] == "test" and len(a["unaligned_mentions"]) == 1
    assert report["n_missing"] == 1 and report["gate_ok"] is False          # C has no label
    assert report["zero_entity_titles"] == 1 and report["n_labelled"] == 2
    rows2, report2 = sl.finalize_labels(inputs[:2], raw, n_failed=0)
    assert report2["gate_ok"] is True
    assert sl.finalize_labels(inputs[:2], raw, n_failed=3)[1]["gate_ok"] is False
    counts = sl.write_labelled(rows2, tmp_path / "lab")
    assert counts == {"test": 1, "pool": 1}
    assert sl.load_labelled(tmp_path / "lab", "test")[0]["parent_asin"] == "A"


def test_annotator_check_f1():
    text = "Anker Power Bank for iPhone 15"
    gold = [{"parent_asin": "A", "text": text, "entities": [[0, 5, "BRAND"], [6, 16, "PRODUCT_TYPE"],
                                                            [21, 30, "COMPATIBLE_DEVICE"]]}]
    same = [{"parent_asin": "A", "text": text, "entities": [list(e) for e in gold[0]["entities"]]}]
    res = sl.annotator_check(same, gold)
    assert res["span_f1"] == 1.0 and res["mention_f1"] == 1.0 and res["n_titles"] == 1
    one_off = [{"parent_asin": "A", "text": text, "entities": [[0, 5, "BRAND"], [6, 16, "PRODUCT_TYPE"]]}]
    res = sl.annotator_check(one_off, gold)
    assert res["span"] == {"p": 1.0, "r": 0.6667, "f1": 0.8}
    assert res["per_label_mention"]["COMPATIBLE_DEVICE"]["f1"] == 0.0
    assert sl.annotator_check([], gold)["n_titles"] == 0


# ---------------------------------------------------------------------------
# The real HTTP path against a local fake llama.cpp server (localhost only)
# ---------------------------------------------------------------------------


def _fake_server(behaviour):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    seen = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append(body)
            user = body["messages"][-1]["content"]
            title = user.split("\n")[0][len("Title: "):]
            code, payload = behaviour(title)
            raw = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}", seen


def test_driver_over_real_http(tmp_path):
    def behaviour(title):
        if "Brand2 " in title:
            return 500, {"error": "overloaded"}                       # HTTP error -> failure after retries
        if "Brand3 " in title:
            return 200, b"<html>not json</html>"                      # garbage -> failure
        return 200, _resp([{"t": title.split()[0], "l": "BRAND"}])

    srv, url, seen = _fake_server(behaviour)
    try:
        out = tmp_path / "labels.jsonl"
        stats = las.run_labelling(_records(5), out, [url], workers_per_server=2, retries=1, retry_sleep=0,
                                  log=lambda *_: None)
    finally:
        srv.shutdown()
    rows = {r["id"]: r for r in _rows(out)}
    assert rows["A0"]["entities"] == [{"text": "Brand0", "label": "BRAND"}] and rows["A0"]["error"] is None
    assert rows["A2"]["entities"] is None and rows["A3"]["entities"] is None
    assert stats["ok"] == 3 and stats["failed"] == 2 and las.exit_code(stats) == 1
    # the request is annotate.py's: JSON-schema constrained, greedy, thinking off, few-shot + the title last
    body = seen[0]
    assert body["temperature"] == 0.0 and body["response_format"]["type"] == "json_schema"
    assert body["chat_template_kwargs"] == {"enable_thinking": False} and body["model"] == "qwen3.5-9b"
    assert body["messages"][0]["role"] == "system" and len(body["messages"]) > 10
    assert rows["A0"]["prompt_version"] == las.prompt_version()


def test_driver_server_down_aborts_over_real_http(tmp_path):
    import socket
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()                                                         # nothing listens on this port now
    stats = las.run_labelling(_records(30), tmp_path / "labels.jsonl", [f"http://127.0.0.1:{port}"],
                              workers_per_server=2, max_consecutive_errors=4, retries=3, retry_sleep=0,
                              log=lambda *_: None)
    assert stats["aborted"] and las.exit_code(stats) == 2 and stats["ok"] == 0


def test_driver_does_not_hang_when_a_worker_crashes(tmp_path):
    """An error outside the per-request handling (here a SystemExit from the call) must stop the run, not hang the join."""
    def call(server, rec):
        raise SystemExit("worker blew up")

    stats = las.run_labelling(_records(10), tmp_path / "labels.jsonl", ["s1"], workers_per_server=2, retries=1,
                              retry_sleep=0, call=call, log=lambda *_: None)
    assert stats["aborted"] and las.exit_code(stats) == 2
