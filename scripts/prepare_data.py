"""Build the 70/30 sample from a CFPB narratives archive export (zip or csv).

  python -m scripts.prepare_data data/raw/<downloaded file>

Reads row by row, so large files do not need to fit in memory.
Synthetic columns all start with "syn_". They are random test values,
not facts about the complaint.
"""
import argparse
import csv
import io
import random
import zipfile
from collections import Counter
from contextlib import contextmanager
from datetime import date, timedelta
from pathlib import Path

SEED = 42
PRODUCT, ISSUE = "Product", "Issue"
TEXT, ID = "Consumer complaint narrative", "Complaint ID"
KEEP = [ID, "Date received", PRODUCT, ISSUE, TEXT]
# prefix of the CFPB product value -> how many rows to sample (total 100)
QUOTA = {"Credit card": 34, "Checking or savings account": 33, "Money transfer": 33}
OUT = Path("data/processed")


@contextmanager
def open_rows(path: Path):
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as z:
            names = [n for n in z.namelist() if n.lower().endswith(".csv")]
            if len(names) != 1:
                raise SystemExit(f"Expected one CSV in the zip, found: {names}")
            with z.open(names[0]) as raw:
                yield csv.DictReader(io.TextIOWrapper(raw, "utf-8-sig", newline=""))
    else:
        with path.open(encoding="utf-8-sig", newline="") as f:
            yield csv.DictReader(f)


def sample(rows, rng):
    """Reservoir sample per product: every matching row has an equal chance."""
    picked = {k: [] for k in QUOTA}
    seen, texts = Counter(), set()
    for row in rows:
        group = next((k for k in QUOTA if row[PRODUCT].startswith(k)), None)
        text = (row[TEXT] or "").strip()
        if "prepaid" in row[PRODUCT].lower():
            continue  # older combined "Credit card or prepaid card" category
        if not group or len(text) < 50 or text in texts:
            continue
        texts.add(text)
        seen[group] += 1
        item = {c: row[c] for c in KEEP}
        if len(picked[group]) < QUOTA[group]:
            picked[group].append(item)
        else:
            j = rng.randrange(seen[group])
            if j < QUOTA[group]:
                picked[group][j] = item
    return picked, seen


def add_synthetic(row, rng):
    # The customer is assumed to have told the bank 1 to 45 days before
    # complaining to the CFPB, moved back to a weekday if needed.
    received = date.fromisoformat(row["Date received"][:10])
    notice = received - timedelta(days=rng.randint(1, 45))
    while notice.weekday() >= 5:
        notice -= timedelta(days=1)
    card = row[PRODUCT].startswith("Credit card")
    row["syn_notice_received_date"] = notice.isoformat()
    row["syn_transaction_type"] = "credit_card" if card else rng.choice(
        ["ach", "pos_debit", "p2p", "atm", "wire"])
    row["syn_new_account"] = str(not card and rng.random() < 0.15)
    row["syn_outside_state"] = str(not card and rng.random() < 0.10)


def split(picked, rng):
    """Hold out 10 per product group, so the 30 cover all three."""
    build, holdout = [], []
    for rows in picked.values():
        rows = list(rows)
        rng.shuffle(rows)
        holdout += rows[:10]
        build += rows[10:]
    return build, holdout


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("export", type=Path)
    args = p.parse_args()
    rng = random.Random(SEED)
    with open_rows(args.export) as reader:
        missing = set(KEEP) - set(reader.fieldnames or [])
        if missing:
            raise SystemExit(f"Missing columns {sorted(missing)}. "
                             f"File has: {reader.fieldnames}")
        picked, seen = sample(reader, rng)
    print("Matching rows found:", dict(seen))
    short = {k: len(v) for k, v in picked.items() if len(v) < QUOTA[k]}
    if short:
        raise SystemExit(f"Not enough rows: {short}. Use another export.")
    build, holdout = split(picked, rng)
    for row in build + holdout:
        add_synthetic(row, rng)
    OUT.mkdir(parents=True, exist_ok=True)
    write(OUT / "build_70.csv", build)
    write(OUT / "holdout_30.csv", holdout)
    print(f"Wrote {len(build)} build rows and {len(holdout)} held-back rows to {OUT}")


if __name__ == "__main__":
    main()
