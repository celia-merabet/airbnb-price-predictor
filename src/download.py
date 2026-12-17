"""Télécharger chaque instantané détaillé du catalogue Inside Airbnb."""
from pathlib import Path
from urllib.request import urlopen, Request
from urllib.parse import quote
from concurrent.futures import ThreadPoolExecutor
import argparse, csv, gzip, hashlib, json, shutil, time

ROOT = Path(__file__).resolve().parents[1]
CITIES = {"bordeaux": "Bordeaux", "lyon": "Lyon", "paris": "Paris", "pays-basque": "Pays Basque"}
CATALOGUES = ("https://insideairbnb.com", "https://beta.insideairbnb.com")
MANIFEST = ROOT / "sources_disponibles.json"

def _get(url):
    return urlopen(Request(url, headers={"User-Agent": "IPSSI-research-data-collector/1.0"}), timeout=120)

def _json(url):
    with _get(url) as f:
        return json.load(f)

def discover():
    """Lire le catalogue publié par les pages publiques, incluant les archives."""
    items, successes = {}, 0
    for base in CATALOGUES:
        try:
            meta = _json(base + "/page-data/get-the-data/page-data.json")
            for key in meta["staticQueryHashes"]:
                query = _json(base + "/page-data/sq/d/" + str(key) + ".json")
                datasets = query.get("data", {}).get("allData", {}).get("datasets")
                if not datasets:
                    continue
                successes += 1
                for d in datasets:
                    slug = d.get("link")
                    if slug not in CITIES:
                        continue
                    day = d["publishDate"]
                    url = quote(d["dataRoot"].rstrip("/") + "/" + day + "/data/listings.csv.gz", safe=":/%")
                    items[slug, day] = {"city": CITIES[slug], "slug": slug, "date": day, "url": url}
        except Exception as e:
            print("Catalogue non accessible :", base, e)
    if not successes or not items:
        raise RuntimeError("Impossible de lire le catalogue public. Utiliser le manifeste fourni.")
    if {r["slug"] for r in items.values()} != set(CITIES):
        raise RuntimeError("Catalogue incomplet : certaines destinations manquent.")
    return sorted(items.values(), key=lambda r: (r["slug"],r["date"]))

def _check(path):
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as f:
        rows = csv.reader(f)
        columns = next(rows)
        if not {"id", "price"}.issubset(columns):
            raise ValueError(f"{path}: fichier inattendu")
        count = sum(1 for _ in rows)
    with path.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    return {"size_bytes": path.stat().st_size, "sha256": sha, "rows": count, "columns": len(columns),
            "quote_column_present": "price_quote_price_per_night" in columns}

def _download(record, force=False):
    path = ROOT / "data/raw" / record["slug"] / record["date"] / "listings.csv.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    for attempt in range(3):
        try:
            if force or not path.exists():
                print("Téléchargement :", record["city"], record["date"], flush=True)
                with _get(record["url"]) as response, temp.open("wb") as target:
                    shutil.copyfileobj(response, target)
                audit = _check(temp)
                temp.replace(path)
            else:
                audit = _check(path)
            return {**record, **audit, "status": "ok", "file": str(path.relative_to(ROOT))}
        except Exception as error:
            temp.unlink(missing_ok=True)
            force = True
            if attempt == 2:
                return {**record, "status": "failed", "error": str(error)}
            time.sleep(2)

def download(force=False, refresh=False):
    records = json.loads(MANIFEST.read_text())
    if refresh:
        # Keep older dates already known, even if they disappear from the site.
        union = {(r["slug"], r["date"]): r for r in records}
        union.update({(r["slug"], r["date"]): r for r in discover()})
        records = sorted(union.values(), key=lambda r: (r["slug"],r["date"]))
        MANIFEST.write_text(json.dumps(records, ensure_ascii=False, indent=2))
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda row: _download(row, force), records))
    audit_path = ROOT / "data/raw/sources.json"
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(results, ensure_ascii=False, indent=2))
    failed = [r for r in results if r["status"] != "ok"]
    print(f"{len(results)-len(failed)}/{len(results)} archives vérifiées.")
    if failed:
        raise RuntimeError("Téléchargements incomplets. Voir data/raw/sources.json, puis relancer.")
    return results

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--force", action="store_true")
    p.add_argument("--refresh", action="store_true", help="Ajouter les dates nouvellement publiées")
    a=p.parse_args()
    download(a.force, a.refresh)
