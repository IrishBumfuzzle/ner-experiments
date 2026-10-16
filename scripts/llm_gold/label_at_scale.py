#!/usr/bin/env python3
"""Large-scale 9B labelling driver for the BADGE-vs-random study.

Reuses the prompt, few-shot titles, response schema and label codes of
``annotate.py`` (the validated gold prompt) and adds what a ~490k-title run
needs: several llama.cpp servers in parallel, an append-only resumable output
and loud failure.

    python label_at_scale.py --input inputs.jsonl --output labels.jsonl \
        --servers http://gnode1:8080 http://gnode2:8080 http://gnode3:8080 http://gnode4:8080 \
        --workers-per-server 12

Input rows: ``{id, text, brand_hint, category}``. Output rows (one per line,
appended as results arrive):

    success  {id, text, entities: [{text, label}], model, finish_reason, latency_s,
              usage, prompt_version, error: null}
    failure  {id, text, entities: null, error: "<reason>", prompt_version}

Failure policy (the 9 Oct ``llm-v2`` run was ruined by Judge calls failing quietly):

* an unparseable / truncated / schema-violating response is a FAILURE row, never
  an empty entity list. ``{"e": []}`` (a valid answer) is the only way to get
  zero entities;
* a failed attempt goes back to the queue (another server may take it) up to
  ``--retries`` more times, then becomes a failure row;
* a server whose last ``--max-consecutive-errors`` attempts all failed is retired;
  when every server is retired the run ABORTS (exit code 2) and the titles not yet
  attempted get no row at all;
* exit code 1 when any title ended as a failure, 0 only when every title succeeded.

Resumable: ids with a success row in ``--output`` are skipped, failures are retried.
Stdlib only and Python 3.6 compatible (it runs as a step inside a GPU job, see
CLUSTER.md: the login node's python3 aborts on thread pools).
"""

import argparse
import hashlib
import json
import os
import queue
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import annotate  # noqa: E402

ANNOTATOR = "qwen3.5-9b"
PROMPT_NAME = "v1"


class BadResponse(ValueError):
    """The server answered but the answer is unusable (not an empty result)."""


def prompt_version():
    """``v1-<10 hex>``: a hash of the system prompt, few-shot demonstrations, schema and label codes."""
    blob = json.dumps([annotate.GUIDELINES, annotate.FEW_SHOT, annotate.RESPONSE_SCHEMA, annotate.CODES],
                      sort_keys=True, ensure_ascii=False)
    return "{}-{}".format(PROMPT_NAME, hashlib.sha1(blob.encode("utf-8")).hexdigest()[:10])


def parse_response(resp):
    """(entities, finish_reason) of a chat-completion payload; ``BadResponse`` if unusable."""
    try:
        choice = resp["choices"][0]
        content = choice["message"]["content"]
        finish = choice.get("finish_reason")
    except (KeyError, IndexError, TypeError, AttributeError):
        raise BadResponse("no choices/message/content in the response")
    if finish == "length":
        raise BadResponse("truncated (finish_reason=length)")
    try:
        data = json.loads(content)
    except (TypeError, ValueError):
        raise BadResponse("content is not JSON: {!r}".format(str(content)[:80]))
    if not isinstance(data, dict) or not isinstance(data.get("e"), list):
        raise BadResponse("JSON has no 'e' list: {!r}".format(str(content)[:80]))
    entities = []
    for e in data["e"]:
        if not isinstance(e, dict):
            raise BadResponse("entity is not an object: {!r}".format(e))
        text, code = e.get("t"), e.get("l")
        if not isinstance(text, str) or not text.strip() or code not in annotate.CODE_TO_LABEL:
            raise BadResponse("bad entity {!r}".format(e))
        entities.append({"text": text, "label": annotate.CODE_TO_LABEL[code]})
    return entities, finish


def make_http_call(model=ANNOTATOR, timeout=300.0, max_tokens=768):
    """``call(server, record) -> response payload`` using annotate.py's request."""
    def call(server, record):
        messages = annotate.build_messages(record, "a", "base")
        return annotate.call_llm(server, model, messages, timeout, max_tokens, "base")
    return call


def load_done(path):
    done = set()
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue  # a torn last line of a killed run
                if row.get("error") is None and row.get("entities") is not None:
                    done.add(row["id"])
    except IOError:
        pass
    return done


def run_labelling(records, output, servers, workers_per_server=12, max_consecutive_errors=20, retries=2,
                  call=None, model=ANNOTATOR, log_every=500, retry_sleep=1.0, log=print):
    """Label ``records`` (resumably) and return the stats dict.

    ``call(server, record)`` is injectable for tests; the default talks to llama.cpp.
    Stats: total, skipped_done, ok, failed, zero_entity, aborted, retired_servers, per_server, seconds.
    """
    call = call or make_http_call(model)
    pv = prompt_version()
    done = load_done(output)
    todo = [r for r in records if r["id"] not in done]
    stats = {"total": len(records), "skipped_done": len(records) - len(todo), "ok": 0, "failed": 0,
             "zero_entity": 0, "aborted": False, "retired_servers": [], "per_server": {s: 0 for s in servers},
             "prompt_version": pv}
    log("label_at_scale: total={} done={} todo={} servers={} prompt={}".format(
        len(records), len(done), len(todo), len(servers), pv))
    if not todo:
        stats["seconds"] = 0.0
        return stats

    q = queue.Queue()
    for r in todo:
        q.put(r)
    lock = threading.Lock()
    attempts = {}
    consecutive = {s: 0 for s in servers}
    alive = set(servers)
    state = {"finished": 0, "stop": False}
    t0 = time.time()
    out = open(output, "a", encoding="utf-8")
    if os.path.getsize(output) > 0:
        with open(output, "rb") as f:   # a killed run can leave a torn last line: start on a fresh one
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                out.write("\n")

    def write(row):
        out.write(json.dumps(row, ensure_ascii=False) + "\n")
        out.flush()

    def finish(row, ok, server=None):
        with lock:
            write(row)
            state["finished"] += 1
            if ok:
                stats["ok"] += 1
                stats["per_server"][server] += 1
                if not row["entities"]:
                    stats["zero_entity"] += 1
            else:
                stats["failed"] += 1
            n = state["finished"]
            if n % log_every == 0 or n == len(todo):
                rate = n / max(time.time() - t0, 1e-6)
                log("  {}/{} ok={} failed={} {:.2f} rec/s eta {:.1f} min".format(
                    n, len(todo), stats["ok"], stats["failed"], rate, (len(todo) - n) / max(rate, 1e-6) / 60))

    def worker(server):
        try:
            _worker(server)
        except BaseException as exc:   # e.g. disk full while appending: stop everything instead of hanging the join
            with lock:
                state["stop"] = True
                stats["aborted"] = True
            log("label_at_scale: worker for {} crashed: {!r}; aborting".format(server, exc))

    def _worker(server):
        while True:
            with lock:
                if state["stop"] or state["finished"] >= len(todo) or server not in alive:
                    return
            try:
                rec = q.get(timeout=0.5)
            except queue.Empty:
                continue
            t_req = time.time()
            try:
                resp = call(server, rec)
                entities, finish_reason = parse_response(resp)
            except Exception as exc:   # any failure of one request is that title's failure, never a dead thread:
                # URLError / HTTPError / timeouts / http.client errors, BadResponse, and a non-JSON HTTP body
                # (json.JSONDecodeError inside annotate.call_llm, e.g. an HTML 502 from a proxy)
                reason = "{}: {}".format(type(exc).__name__, exc)
                with lock:
                    consecutive[server] += 1
                    attempts[rec["id"]] = attempts.get(rec["id"], 0) + 1
                    n_try = attempts[rec["id"]]
                    dead = consecutive[server] >= max_consecutive_errors
                    if dead and server in alive:
                        alive.discard(server)
                        stats["retired_servers"].append(server)
                        log("label_at_scale: retiring {} after {} consecutive errors (last: {})".format(
                            server, consecutive[server], reason))
                        if not alive:
                            state["stop"] = True
                            stats["aborted"] = True
                            log("label_at_scale: ALL SERVERS RETIRED, aborting")
                if n_try <= retries:
                    q.put(rec)  # another attempt, maybe on another server
                    time.sleep(retry_sleep)
                else:
                    finish({"id": rec["id"], "text": rec["text"], "entities": None, "error": reason,
                            "prompt_version": pv}, False)
                if dead:
                    return
                continue
            with lock:
                consecutive[server] = 0
            finish({"id": rec["id"], "text": rec["text"], "entities": entities, "model": model,
                    "finish_reason": finish_reason, "latency_s": round(time.time() - t_req, 3),
                    "usage": resp.get("usage") if isinstance(resp, dict) else None,
                    "prompt_version": pv, "error": None}, True, server)

    threads = [threading.Thread(target=worker, args=(s,), daemon=True)
               for s in servers for _ in range(workers_per_server)]
    for t in threads:
        t.start()
    try:
        for t in threads:
            while t.is_alive():
                t.join(0.5)
    except KeyboardInterrupt:
        with lock:
            state["stop"] = True
        stats["aborted"] = True
        log("label_at_scale: interrupted")
    finally:
        out.close()
    stats["seconds"] = round(time.time() - t0, 1)
    stats["unattempted"] = len(todo) - stats["ok"] - stats["failed"]
    return stats


def exit_code(stats):
    """2 aborted / 1 some titles failed or were never attempted / 0 all succeeded."""
    if stats.get("aborted"):
        return 2
    if stats.get("failed") or stats.get("unattempted"):
        return 1
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True, help="JSONL of {id, text, brand_hint, category}")
    p.add_argument("--output", required=True, help="JSONL appended to (resumable)")
    p.add_argument("--servers", nargs="+", required=True, help="llama.cpp server base URLs")
    p.add_argument("--model", default=ANNOTATOR)
    p.add_argument("--workers-per-server", type=int, default=12, help="parallel requests per server (= its --parallel)")
    p.add_argument("--max-consecutive-errors", type=int, default=20)
    p.add_argument("--retries", type=int, default=2, help="extra attempts per title before a failure row")
    p.add_argument("--timeout", type=float, default=300.0)
    p.add_argument("--max-tokens", type=int, default=768)
    p.add_argument("--limit", type=int, default=0, help="only the first N input rows (0 = all)")
    args = p.parse_args(argv)

    with open(args.input, encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    if args.limit:
        records = records[:args.limit]
    stats = run_labelling(records, args.output, args.servers, args.workers_per_server, args.max_consecutive_errors,
                          args.retries, make_http_call(args.model, args.timeout, args.max_tokens), args.model)
    print(json.dumps(stats, indent=2))
    code = exit_code(stats)
    if code:
        print("label_at_scale: NOT clean (exit {}): failed={} unattempted={} aborted={}".format(
            code, stats["failed"], stats.get("unattempted"), stats["aborted"]), file=sys.stderr)
    return code


if __name__ == "__main__":
    sys.exit(main())
