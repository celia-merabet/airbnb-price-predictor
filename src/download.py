"""Téléchargement des instantanés Inside Airbnb, septembre 2026."""
from pathlib import Path
from urllib.request import urlretrieve
import argparse, gzip, hashlib, json
ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "paris": "https://data.insideairbnb.com/france/ile-de-france/paris/2026-09-16/data/listings.csv.gz",
    "lyon": "https://data.insideairbnb.com/france/auvergne-rhone-alpes/lyon/2026-09-17/data/listings.csv.gz",
}
def download(force=False):
    folder = ROOT / "data/raw"
    folder.mkdir(parents=True, exist_ok=True)
    records = {}
    for city, url in SOURCES.items():
        path = folder / f"{city}.csv.gz"
        if force or not path.exists():
            temp = path.with_suffix(".tmp")
            print("Téléchargement :", url, flush=True)
            urlretrieve(url, temp)
            with gzip.open(temp, "rb") as f: f.read(1024)
            temp.replace(path)
        records[city] = {"url": url, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    (folder / "sources.json").write_text(json.dumps(records, indent=2))
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--force", action="store_true")
    download(p.parse_args().force)
