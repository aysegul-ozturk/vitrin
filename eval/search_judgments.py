"""Read and write search relevance judgments (eval/search_judgments.csv).

One row per (query, product) a person has judged:
    grade 2 = exactly what the query asks for
    grade 1 = related or partly matching (right franchise, wrong platform...)
    grade 0 = not relevant
"""
import csv
from collections import defaultdict
from pathlib import Path

QUERIES_FILE = Path("eval/search_queries.txt")
JUDGMENTS_FILE = Path("eval/search_judgments.csv")
FIELDS = ["query", "parent_asin", "grade", "title"]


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


def read_judgments(path=JUDGMENTS_FILE):
    """query -> {parent_asin: grade}"""
    judgments = defaultdict(dict)
    path = Path(path)
    if path.exists():
        with path.open(newline="") as f:
            for row in csv.DictReader(f):
                judgments[row["query"]][row["parent_asin"]] = int(row["grade"])
    return dict(judgments)


def append_judgment(query, parent_asin, grade, title, path=JUDGMENTS_FILE):
    path = Path(path)
    new_file = not path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow({"query": query, "parent_asin": parent_asin, "grade": grade, "title": title})
