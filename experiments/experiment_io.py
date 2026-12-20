"""All paths are relative to the repository, independent of the caller's cwd."""
import csv
import gzip
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'
FIGURES = ROOT / 'figures'
DATA = ROOT / 'data' / 'cora'
TOL = 1e-6
METHODS = ('Jacobi', 'GS')


def save_table(name, rows):
    """Keep UTF-8 BOM for Excel. An empty field indicates an undefined quantity."""
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / name
    op = gzip.open if path.suffix == '.gz' else open
    with op(path, 'wt', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def read_table(name):
    with (RESULTS / name).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))
