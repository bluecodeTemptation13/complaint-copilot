"""List the CFPB product and issue values seen in the BUILD set only.

  python -m scripts.build_taxonomy

The held-back 30 are never read, so they cannot shape the allowed lists.
"""
import csv
import json
from pathlib import Path

BUILD = Path("data/processed/build_70.csv")
OUT = Path("config/taxonomy.json")

rows = list(csv.DictReader(BUILD.open(encoding="utf-8", newline="")))
taxonomy = {
    "source": "build_70.csv",
    "products": sorted({r["Product"] for r in rows}),
    "issues": sorted({r["Issue"] for r in rows}),
    "issues_by_product": {
        product: sorted({r["Issue"] for r in rows if r["Product"] == product})
        for product in sorted({r["Product"] for r in rows})
    },
}
OUT.write_text(json.dumps(taxonomy, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"{len(taxonomy['products'])} products and {len(taxonomy['issues'])} issues "
      f"from {len(rows)} rows. Wrote {OUT}")
