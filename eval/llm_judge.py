"""A scripted LLM relevance judge, evaluated against the human audit.

    python -m eval.llm_judge audit            # judge the human-audited pairs, report agreement
    python -m eval.llm_judge pool             # judge eval/search_pool.csv, append to the judgments
    python -m eval.llm_judge pool --dry-run   # show the first prompt, call nothing

The first 1,816 judgments were made by an LLM in a chat session, following
eval/labeling_guidelines.md. That is hard to reproduce. This judge sends
the same guidelines with a fixed prompt to a fixed model at temperature 0,
so anyone with an API key can regenerate the labels, and it is measured the
same way as the session labels: against the human grades in
eval/search_audit.csv (`audit` command, Cohen's kappa).

Two backends:
- anthropic (default): needs ANTHROPIC_API_KEY; API usage is billed per token,
  separately from a Claude subscription. Model: VITRIN_JUDGE_MODEL.
- ollama: a local open model, free, e.g. `ollama pull qwen2.5:7b`, then
  `--backend ollama --model qwen2.5:7b`. Slower and usually weaker; the
  `audit` command measures how much weaker.
Every answer is cached in eval/llm_judge_cache.jsonl, keyed by model,
prompt version and pair, so reruns are free and an interrupted run resumes.
"""
import argparse
import csv
import hashlib
import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path

from eval.search_judgments import JUDGMENTS_FILE, read_judgments

GUIDELINES = Path("eval/labeling_guidelines.md")
POOL_FILE = Path("eval/search_pool.csv")
AUDIT_FILE = Path("eval/search_audit.csv")
CACHE_FILE = Path("eval/llm_judge_cache.jsonl")
JUDGE_AUDIT_FILE = Path("eval/llm_judge_audit.csv")
MODEL = os.environ.get("VITRIN_JUDGE_MODEL", "claude-sonnet-5-5")
BATCH = 15

SYSTEM = """You grade search results for an online video game store (Amazon, video games category).
For each product, decide how well it answers the shopper's query, using these guidelines exactly:

{guidelines}

Answer with a JSON array only, one object per product, in the order given:
[{{"id": "<product id>", "grade": 0 | 1 | 2}}, ...]
No text before or after the array."""


def prompt_version():
    """Changes whenever the guidelines or the prompt change; part of the cache key."""
    text = SYSTEM + GUIDELINES.read_text()
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def system_prompt():
    return SYSTEM.format(guidelines=GUIDELINES.read_text())


def user_prompt(query, products):
    lines = [f'Query: "{query}"', "", "Products:"]
    for p in products:
        line = f"- id {p['parent_asin']}: {p['title']}"
        if p.get("store"):
            line += f" | brand/store: {p['store']}"
        if p.get("features"):
            line += f" | details: {p['features'][:200]}"
        lines.append(line)
    return "\n".join(lines)


def parse_grades(text, ids):
    """{id: grade} from the model's answer; raises ValueError if incomplete."""
    match = re.search(r"[\[{].*[\]}]", text, re.S)
    if not match:
        raise ValueError("no JSON in the answer")
    try:
        data = json.loads(match.group(0))
        if isinstance(data, dict):  # {"grades": [...]} from structured output
            data = data.get("grades", [])
        grades = {str(item.get("id") or item.get("product_id") or item.get("asin")): int(item["grade"])
                  for item in data}
    except (json.JSONDecodeError, KeyError, TypeError, AttributeError, ValueError) as exc:
        raise ValueError(f"unreadable answer: {exc}") from exc
    missing = [i for i in ids if i not in grades]
    bad = {i: g for i, g in grades.items() if g not in (0, 1, 2)}
    if missing or bad:
        raise ValueError(f"missing {missing[:3]}, invalid {list(bad.items())[:3]}")
    return {i: grades[i] for i in ids}


class Cache:
    def __init__(self, path=CACHE_FILE):
        self.path = Path(path)
        self.entries = {}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                e = json.loads(line)
                self.entries[(e["model"], e["prompt"], e["query"], e["parent_asin"])] = e["grade"]

    def get(self, model, version, query, asin):
        return self.entries.get((model, version, query, asin))

    def put(self, model, version, query, grades):
        with self.path.open("a") as f:
            for asin, grade in grades.items():
                self.entries[(model, version, query, asin)] = grade
                f.write(json.dumps({"model": model, "prompt": version, "query": query,
                                    "parent_asin": asin, "grade": grade}) + "\n")


class AnthropicJudge:
    def __init__(self, model=MODEL, client=None):
        self.model = model
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        self.client = client

    def __call__(self, system, user):
        response = self.client.messages.create(model=self.model, max_tokens=2000, temperature=0,
                                               system=system, messages=[{"role": "user", "content": user}])
        return "".join(block.text for block in response.content if getattr(block, "type", "") == "text")


class OllamaJudge:
    """A local model served by Ollama (http://localhost:11434). Structured
    output (a JSON schema in `format`) keeps small models to the answer shape."""

    SCHEMA = {"type": "object", "required": ["grades"], "properties": {"grades": {
        "type": "array", "items": {"type": "object", "required": ["id", "grade"], "properties": {
            "id": {"type": "string"}, "grade": {"type": "integer", "enum": [0, 1, 2]}}}}}}

    def __init__(self, model, url=os.environ.get("OLLAMA_URL", "http://localhost:11434")):
        import httpx

        self.model, self.http = model, httpx.Client(base_url=url, timeout=300)

    def __call__(self, system, user):
        response = self.http.post("/api/chat", json={
            "model": self.model, "stream": False, "format": self.SCHEMA,
            "options": {"temperature": 0, "num_ctx": 8192},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
        response.raise_for_status()
        return response.json()["message"]["content"]


def judge(rows, ask, model=MODEL, cache=None, retries=3, log=print):
    """rows: dicts with query, parent_asin, title (+ store, features).
    Returns {(query, asin): grade}. Cached pairs are not sent again."""
    cache = cache or Cache()
    version, system = prompt_version(), system_prompt()
    by_query = defaultdict(list)
    for r in rows:
        by_query[r["query"]].append(r)
    out, calls = {}, 0
    for query, products in by_query.items():
        todo = []
        for p in products:
            g = cache.get(model, version, query, p["parent_asin"])
            if g is None:
                todo.append(p)
            else:
                out[(query, p["parent_asin"])] = g
        for start in range(0, len(todo), BATCH):
            chunk = todo[start:start + BATCH]
            ids = [p["parent_asin"] for p in chunk]
            for attempt in range(retries + 1):
                try:
                    grades = parse_grades(ask(system, user_prompt(query, chunk)), ids)
                    break
                except ValueError as exc:
                    if attempt == retries:
                        raise
                    log(f"  retrying {query!r}: {exc}")
                    time.sleep(1 + attempt)
            calls += 1
            cache.put(model, version, query, grades)
            out.update({(query, a): g for a, g in grades.items()})
        log(f"{query!r}: {len(products)} products ({len(todo)} new)")
    log(f"{calls} API calls, prompt {version}, model {model}")
    return out


def details(asins):
    from eval.export_pool import product_details

    return product_details(asins)


def read_csv(path):
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f))


def audit_command(ask, model, args):
    """Judge the human-audited pairs and compare with the human and with the session labels."""
    from eval.agreement import bootstrap, stats

    audit = read_csv(AUDIT_FILE)
    titles = {(r["query"], r["parent_asin"]): r["title"] for r in read_csv(JUDGMENTS_FILE)}
    info = details({r["parent_asin"] for r in audit})
    rows = [{"query": r["query"], "parent_asin": r["parent_asin"],
             "title": titles.get((r["query"], r["parent_asin"]), ""),
             "store": info.get(r["parent_asin"], ("", ""))[0],
             "features": info.get(r["parent_asin"], ("", ""))[1]} for r in audit]
    grades = judge(rows, ask, model)
    with JUDGE_AUDIT_FILE.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["query", "parent_asin", "judge_grade", "session_grade",
                                          "human_grade", "round", "model", "prompt"])
        w.writeheader()
        for r in audit:
            w.writerow({"query": r["query"], "parent_asin": r["parent_asin"],
                        "judge_grade": grades[(r["query"], r["parent_asin"])], "session_grade": r["llm_grade"],
                        "human_grade": r["human_grade"], "round": r.get("round") or "1",
                        "model": model, "prompt": prompt_version()})
    lines = ["| labels vs human | pairs | exact | relevant vs not | kappa | quadratic kappa |",
             "|---|---|---|---|---|---|"]
    for name, key in (("chat-session LLM (current labels)", "llm_grade"), (f"scripted judge ({model})", "judge")):
        pairs = [(grades[(r["query"], r["parent_asin"])] if key == "judge" else int(r[key]), int(r["human_grade"]))
                 for r in audit]
        s = stats(pairs)
        boot_rows = [{"query": r["query"], "llm_grade": str(p[0]), "human_grade": str(p[1])}
                     for r, p in zip(audit, pairs)]
        lo, hi = bootstrap(boot_rows, "kappa_quadratic")
        lines.append(f"| {name} | {s['n']} | {s['exact']:.0%} | {s['relevant_vs_not']:.0%} | "
                     f"{s['kappa']:.2f} | {s['kappa_quadratic']:.2f} [{lo:.2f}, {hi:.2f}] |")
    md = "# Scripted judge vs the human audit\n\n" + "\n".join(lines) + "\n"
    print(md)
    Path("results").mkdir(exist_ok=True)
    Path("results/llm_judge_audit.md").write_text(md)


def pool_command(ask, model, args):
    pool = read_csv(POOL_FILE)
    judged = read_judgments()
    rows = [r for r in pool if r["parent_asin"] not in judged.get(r["query"], {})]
    if args.limit:
        rows = rows[:args.limit]
    if not rows:
        print(f"nothing to judge: every pair in {POOL_FILE} is already judged (run make export-pool first)")
        return
    if args.dry_run:
        q = rows[0]["query"]
        print(system_prompt()[:1500], "\n...\n\n" + user_prompt(q, [r for r in rows if r["query"] == q][:BATCH]))
        print(f"\n{len(rows)} pairs in {len({r['query'] for r in rows})} queries, "
              f"about {sum(-(-n // BATCH) for n in _counts(rows))} calls")
        return
    grades = judge(rows, ask, model)
    from eval.search_judgments import append_judgment

    for r in rows:
        append_judgment(r["query"], r["parent_asin"], grades[(r["query"], r["parent_asin"])], r["title"],
                        labeler=f"{model}@{prompt_version()}")
    print(f"appended {len(rows)} judgments to {JUDGMENTS_FILE}")


def _counts(rows):
    c = defaultdict(int)
    for r in rows:
        c[r["query"]] += 1
    return c.values()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["audit", "pool"])
    parser.add_argument("--backend", default="anthropic", choices=["anthropic", "ollama"])
    parser.add_argument("--model", default=None, help=f"default: {MODEL} (anthropic), qwen2.5:7b (ollama)")
    parser.add_argument("--limit", type=int, help="pool: only the first N pairs")
    parser.add_argument("--dry-run", action="store_true", help="pool: print the prompt, call nothing")
    args = parser.parse_args()
    if args.backend == "ollama":
        model = args.model or "qwen2.5:7b"
        ask, label = (None if args.dry_run else OllamaJudge(model)), f"ollama/{model}"
    else:
        model = args.model or MODEL
        ask, label = (None if args.dry_run else AnthropicJudge(model)), model
    {"audit": audit_command, "pool": pool_command}[args.command](ask, label, args)


if __name__ == "__main__":
    main()
