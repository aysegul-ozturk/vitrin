"""Read and write search relevance judgments (eval/search_judgments.csv).

One row per judged (query, product). `labeler` says who judged it:
"claude-chat" (an LLM in a chat session, rounds 1-2), "<model>@<prompt>"
(the scripted judge, eval/llm_judge.py) or "human" (eval/label_search.py).
Grades:
    grade 2 = exactly what the query asks for
    grade 1 = related or partly matching (right franchise, wrong platform...)
    grade 0 = not relevant
"""
import csv
from collections import defaultdict
from pathlib import Path

QUERIES_FILE = Path("eval/search_queries.txt")
JUDGMENTS_FILE = Path("eval/search_judgments.csv")
FIELDS = ["query", "parent_asin", "grade", "title", "labeler"]


def read_queries(path=QUERIES_FILE):
    lines = Path(path).read_text().splitlines()
    return [line.strip() for line in lines if line.strip() and not line.startswith("#")]


def read_query_types(path=QUERIES_FILE):
    """query -> type, from the '# --- type' headers in the queries file."""
    types, current = {}, "other"
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line.startswith("# ---"):
            current = line[len("# ---"):].strip()
        elif line and not line.startswith("#"):
            types[line] = current
    return types


def read_query_sets(path=QUERIES_FILE):
    """query -> set name, from '# === set: name' headers (default "dev")."""
    sets, current = {}, "dev"
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line.startswith("# === set:"):
            current = line[len("# === set:"):].strip()
        elif line and not line.startswith("#"):
            sets[line] = current
    return sets


def read_judgments(path=JUDGMENTS_FILE):
    """query -> {parent_asin: grade}"""
    judgments = defaultdict(dict)
    path = Path(path)
    if path.exists():
        with path.open(newline="") as f:
            for row in csv.DictReader(f):
                judgments[row["query"]][row["parent_asin"]] = int(row["grade"])
    return dict(judgments)


def append_judgment(query, parent_asin, grade, title, path=JUDGMENTS_FILE, *, labeler="human"):
    path = Path(path)
    new_file = not path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow({"query": query, "parent_asin": parent_asin, "grade": grade, "title": title,
                         "labeler": labeler})
