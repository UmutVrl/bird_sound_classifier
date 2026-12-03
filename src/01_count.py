import os, requests
from dotenv import load_dotenv

load_dotenv()
KEY = os.environ["XC_API_KEY"]
HEADERS = {"User-Agent": "bird-classifier-student-project/0.1"}
# Bastankara, Karatavuk, Kizilgerdan
# https://en.wikipedia.org/wiki/Great_tit
# https://en.wikipedia.org/wiki/Common_blackbird
# https://en.wikipedia.org/wiki/European_robin
SPECIES = ["Parus major", "Turdus merula", "Erithacus rubecula"]


# https://xeno-canto.org/explore/api
for name in SPECIES:
    gen, sp = name.split()
    for q in ["A", "B"]:
        r = requests.get(
            "https://xeno-canto.org/api/3/recordings",
            params={"query": f"gen:{gen} sp:{sp} q:{q}", "key": KEY, "per_page": 100},
            headers=HEADERS,
        )
        print(name, q, r.status_code, r.json().get("numRecordings")) #name, quality, HTTP status, record count