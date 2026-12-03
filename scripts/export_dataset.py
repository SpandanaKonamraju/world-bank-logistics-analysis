"""Export the existing cleaned table without changing values or refitting models."""
from pathlib import Path
import csv

root = Path(__file__).resolve().parents[1]
source = root / "data/processed/logistics_2022_clean.csv"
target = root / "world-bank-logistics-data.csv"
rows = list(csv.DictReader(source.open(newline="", encoding="utf-8")))
assert rows, "Cleaned dataset is empty"
assert len({(r["iso3"], r["api_year"]) for r in rows}) == len(rows)
assert all(1 <= float(r[c]) <= 5 for r in rows for c in ("infrastructure", "services"))
target.write_bytes(source.read_bytes())
assert target.read_bytes() == source.read_bytes()
print(f"Exported {len(rows)} rows and {len(rows[0])} columns; exact copy verified.")
