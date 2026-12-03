import os, requests, time, pandas as pd
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()
KEY = os.environ["XC_API_KEY"]
HEADERS = {"User-Agent": "bird-classifier-project"}
URL = "https://xeno-canto.org/api/3/recordings"
SPECIES = {
    "great_tit": ("Parus", "major"),
    "blackbird": ("Turdus", "merula"),
    "robin": ("Erithacus", "rubecula"),
}
N = 100

ROOT = Path(__file__).resolve().parent.parent   # project root (parent of src)
RAW = ROOT / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)
print("Saving to:", RAW, flush=True)

def fetch_page(gen, sp, page):
    for attempt in range(4):
        try:
            resp = requests.get(URL, headers=HEADERS, timeout=(10, 120), params={
                "query": f'gen:{gen} sp:{sp} q:">C"', "key": KEY,
                "per_page": 100, "page": page})
            resp.raise_for_status()
            return resp.json()
        except (requests.RequestException, ValueError) as e:
            print(f"  API attempt {attempt+1} failed: {e!r}", flush=True)
            time.sleep(5 * (attempt + 1))
    return None

rows = []
for label, (gen, sp) in SPECIES.items():
    print(f"Querying {label}...", flush=True)
    resp = requests.get(URL, headers=HEADERS, timeout=30, params={
        "query": f'gen:{gen} sp:{sp} q:">C"', "key": KEY, "per_page": 100})
    print("API status:", resp.status_code, flush=True)
    data = resp.json()
    if "recordings" not in data:
        print("API error:", data, flush=True)   # bad key / bad query shows up here
        continue

    good = []
    page = 1
    while len(good) < N:
        data = fetch_page(gen, sp, page)
        if not data or "recordings" not in data:
            print("API problem:", data, flush=True)
            break
        good += [x for x in data["recordings"]
                 if not x["also"] and x["file"] and x["file"] != "restricted_species"]
        print(f"  page {page}/{data.get('numPages')} -> {len(good)} usable", flush=True)
        if page >= int(data.get("numPages", 1)):
            break
        page += 1
        time.sleep(1)
    print(label, "usable:", len(good), flush=True)

    for i, x in enumerate(good[:N], 1):
        path = RAW / f"{label}_{x['id']}.mp3"
        if not path.exists():
            for attempt in range(3):
                try:
                    r = requests.get(x["file"], headers=HEADERS, timeout=60)
                    if r.status_code == 200:
                        path.write_bytes(r.content)
                        break
                    print("  status", r.status_code, "for", x["id"], flush=True)
                except requests.RequestException as e:
                    print("  error:", e, flush=True)
                time.sleep(3)
            else:
                print("  skipped", x["id"], flush=True)
                continue
            time.sleep(1)  # be polite to the server
        print(f"  {label} {i}/{min(N, len(good))}", flush=True)
        rows.append({"id": x["id"], "species": label, "recordist": x["rec"],
                     "licence": x["lic"], "quality": x["q"],
                     "length": x["length"], "file": path.name})

df = pd.DataFrame(rows)
df.to_csv(ROOT / "data" / "metadata.csv", index=False)
print(df.species.value_counts())