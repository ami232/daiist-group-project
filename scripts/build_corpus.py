"""
Build the document part of the RAG corpus from official US government sources. Run once:

    uv run python scripts/build_corpus.py            # fact sheets (needs your own internet; ~1 minute)
    uv run python scripts/build_corpus.py --crs      # also re-download the CRS reports (already committed)

Then embed everything once with `uv run python rag.py build` and commit data/.

The corpus has three parts (data/corpus/sources.csv lists every document):
- The Vauban-IMINT aircraft database (data/aircraft_specs.json): one structured record per aircraft.
- Official fact sheets of the US Air Force (af.mil) and US Navy (navy.mil) for the US types.
- Congressional Research Service (CRS) reports on these aircraft, read from EveryCRSReport.com, which
  republishes CRS reports unchanged. Only paragraphs that name one of the 20 detectable types are kept,
  at most 4,000 words per report, so no single report dominates.

All of these are works of the US federal government and therefore in the public domain (17 U.S.C. 105).

af.mil and navy.mil refuse scripts (HTTP 403), even from a home connection. The fact sheets in
data/corpus/ were therefore read in a real browser (the article text from "Mission" to "Point of
Contact", photo captions removed: the same extraction as fact_sheet_text() below) on 1 Dec 2026 and
saved; this script skips sheets already saved unless run with --refetch. Five sheets (F-22, KC-10,
KC-135, P-3C, F/A-18) could not be read before the deadline; those types are covered by the CRS reports.
"""

import csv
import html
import re
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "data" / "corpus"
SOURCES = CORPUS / "sources.csv"
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36"
LICENCE = "US Government work, public domain (17 U.S.C. 105)"
MAX_WORDS_PER_REPORT = 4000

FACT_SHEETS = [  # (id, aircraft, publisher, title, url)
    ("usaf_b1b", "B-1B", "US Air Force", "B-1B Lancer fact sheet", "https://www.af.mil/About-Us/Fact-Sheets/Display/Article/104500/b-1b-lancer/"),
    ("usaf_b52", "B-52", "US Air Force", "B-52H Stratofortress fact sheet", "https://www.af.mil/About-Us/Fact-Sheets/Display/Article/104465/b-52h-stratofortress/"),
    ("usaf_c130", "C-130", "US Air Force", "C-130 Hercules fact sheet", "https://www.af.mil/About-Us/Fact-Sheets/Display/Article/1555054/c-130-hercules/"),
    ("usaf_c17", "C-17", "US Air Force", "C-17 Globemaster III fact sheet", "https://www.af.mil/About-Us/Fact-Sheets/Display/Article/1529726/c-17-globemaster-iii/"),
    ("usaf_c5", "C-5", "US Air Force", "C-5M Super Galaxy fact sheet", "https://www.af.mil/About-Us/Fact-Sheets/Display/Article/104492/c-5m-super-galaxy/"),
    ("usaf_e3", "E-3", "US Air Force", "E-3 Sentry (AWACS) fact sheet", "https://www.af.mil/About-Us/Fact-Sheets/Display/Article/104504/e-3-sentry-awacs/"),
    ("usaf_e8", "E-8", "US Air Force", "E-8C Joint STARS fact sheet", "https://www.af.mil/About-Us/Fact-Sheets/Display/Article/104507/e-8c-joint-stars/"),
    ("usaf_f15", "F-15", "US Air Force", "F-15 Eagle fact sheet", "https://www.af.mil/About-Us/Fact-Sheets/Display/Article/104501/f-15-eagle/"),
    ("usaf_f16", "F-16", "US Air Force", "F-16 Fighting Falcon fact sheet", "https://www.af.mil/About-Us/Fact-Sheets/Display/Article/104505/f-16-fighting-falcon/"),
    ("usaf_f22", "F-22", "US Air Force", "F-22 Raptor fact sheet", "https://www.af.mil/About-Us/Fact-Sheets/Display/Article/104506/f-22-raptor/"),
    ("usaf_kc10", "KC-10", "US Air Force", "KC-10 Extender fact sheet", "https://www.af.mil/About-Us/Fact-Sheets/Display/Article/104520/kc-10-extender/"),
    ("usaf_kc135", "KC-135", "US Air Force", "KC-135 Stratotanker fact sheet", "https://www.af.mil/About-Us/Fact-Sheets/Display/Article/1529736/kc-135-stratotanker/"),
    ("navy_p3c", "P-3C", "US Navy", "P-3C Orion fact file", "https://www.navy.mil/Resources/Fact-Files/Display-FactFiles/Article/2166367/p-3c-orion/"),
    ("navy_fa18", "FA-18", "US Navy", "F/A-18A-D Hornet and F/A-18E/F Super Hornet fact file", "https://www.navy.mil/Resources/Fact-Files/Display-FactFiles/Article/2383479/fa-18a-d-hornet-and-fa-18ef-super-hornet-strike-fighter/"),
]

CRS_REPORTS = ["R45861", "RL33640", "R44463", "RL34398", "RL31673", "RL30624", "RL34264", "RL30685",
               "IF13184", "R44108", "IF12045", "R41284", "R47476", "R46937", "RL30730"]

sys.path.insert(0, str(ROOT))
from rag import aircraft_in  # noqa: E402  (names of the 20 types the detector knows)


def fetch(url: str) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": UA, "Accept-Language": "en-US,en;q=0.9"})
    with urllib.request.urlopen(request, timeout=40) as response:
        return response.read().decode("utf-8", errors="ignore")


def html_to_lines(page: str) -> list[str]:
    page = re.sub(r"(?is)<(script|style|noscript|nav|header|footer)\b.*?</\1>", " ", page)
    page = re.sub(r"(?i)<br\s*/?>|</(p|li|div|tr|h[1-6]|td|dt|dd)>", "\n", page)
    text = html.unescape(re.sub(r"<[^>]+>", " ", page))
    return [" ".join(line.split()) for line in text.split("\n") if line.strip()]


def fact_sheet_text(page: str) -> tuple[str, bool]:
    """The fact sheet's body, from "Mission"/"Description" to "Point of Contact"/"Last Update".
    Returns (text, found_markers)."""
    lines = html_to_lines(page)
    start = next((i for i, l in enumerate(lines) if re.match(r"(?i)^(mission|description)\b", l)), None)
    if start is None:
        return "\n".join(l for l in lines if len(l.split()) >= 8), False
    end = next((i for i in range(start + 1, len(lines))
                if re.match(r"(?i)^(point of contact|\(current as of|last update|related (fact sheets|links|content))", lines[i])),
               len(lines))
    return "\n".join(lines[start:end]), True


def crs_paragraphs(report_id: str) -> tuple[dict, list[str]]:
    page = fetch(f"https://www.everycrsreport.com/reports/{report_id}.html")
    title = html.unescape(re.search(r"<title>(.*?)</title>", page, re.S).group(1)).split(" - EveryCRSReport")[0].strip()
    date = re.sub(r"<[^>]+>", "", re.search(r'class="[^"]*report-version-date[^"]*">(.*?)</div>', page, re.S).group(1)).strip()
    href = re.search(r'href="(/files/[^"]+\.html)"', page).group(1)
    url = "https://www.everycrsreport.com" + href
    raw = fetch(url)
    paragraphs = []
    for line in raw.split("\n"):  # these files are PDF conversions: one paragraph per line
        t = " ".join(html.unescape(re.sub(r"<[^>]+>", " ", line)).split())
        if not t or re.match(r"^(\d{1,3} |Congressional Research Service|https?://)", t) or re.fullmatch(r"\d{1,3}", t):
            continue
        t = re.sub(r"(?<=[a-z\.,\)”\"’])(\d{1,3})(?=[\s,;]|$)", "", t)  # footnote markers
        if len(t.split()) >= 20 and aircraft_in(t):
            paragraphs.append(t)
    kept, words = [], 0
    for p in paragraphs:  # in document order, up to the cap
        if words + len(p.split()) > MAX_WORDS_PER_REPORT:
            break
        kept.append(p)
        words += len(p.split())
    meta = {"publisher": "Congressional Research Service", "title": f"{title} ({report_id}, {date})", "url": url}
    return meta, kept


def read_sources() -> dict[str, dict]:
    if not SOURCES.is_file():
        return {}
    with SOURCES.open(newline="", encoding="utf-8") as f:
        return {r["id"]: r for r in csv.DictReader(f)}


def write_sources(rows: dict[str, dict]) -> None:
    fields = ["id", "kind", "aircraft", "publisher", "title", "url", "licence", "words", "file"]
    with SOURCES.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in sorted(rows.values(), key=lambda r: (r["kind"], r["id"])):
            writer.writerow({k: row.get(k, "") for k in fields})


def main() -> None:
    CORPUS.mkdir(parents=True, exist_ok=True)
    (CORPUS / "raw").mkdir(exist_ok=True)
    rows = read_sources()
    failed = []
    for doc_id, aircraft, publisher, title, url in FACT_SHEETS:
        if (CORPUS / f"{doc_id}.txt").is_file() and "--refetch" not in sys.argv:
            continue  # already saved
        try:
            page = fetch(url)
        except Exception as error:  # noqa: BLE001
            failed.append(f"{doc_id}: {error}")
            print(f"  FAILED {doc_id}: {error}")
            continue
        (CORPUS / "raw" / f"{doc_id}.html").write_text(page, encoding="utf-8")
        text, found = fact_sheet_text(page)
        (CORPUS / f"{doc_id}.txt").write_text(text, encoding="utf-8")
        words = len(text.split())
        rows[doc_id] = {"id": doc_id, "kind": "fact_sheet", "aircraft": aircraft, "publisher": publisher, "title": title,
                        "url": url, "licence": LICENCE, "words": words, "file": f"data/corpus/{doc_id}.txt"}
        print(f"  {doc_id:11s} {words:5d} words{'' if found else '  (no Mission/Description heading found: check it)'}")
        time.sleep(1)
    if "--crs" in sys.argv:
        for report_id in CRS_REPORTS:
            meta, paragraphs = crs_paragraphs(report_id)
            doc_id = f"crs_{report_id.lower()}"
            (CORPUS / f"{doc_id}.txt").write_text("\n\n".join(paragraphs), encoding="utf-8")
            words = sum(len(p.split()) for p in paragraphs)
            covered = sorted({a for p in paragraphs for a in aircraft_in(p)})
            rows[doc_id] = {"id": doc_id, "kind": "crs_report", "aircraft": ";".join(covered), "licence": LICENCE,
                            "words": words, "file": f"data/corpus/{doc_id}.txt"} | meta
            print(f"  {doc_id:11s} {words:5d} words  {meta['title'][:70]}")
            time.sleep(1)
    write_sources(rows)
    records_words = sum(len(t.split()) for t in _record_texts())
    docs_words = sum(int(r["words"]) for r in rows.values())
    print(f"\nDocuments: {len(rows)} ({docs_words:,} words) + aircraft database ({records_words:,} words) "
          f"= {docs_words + records_words:,} words.")
    if failed:
        print("Some downloads failed (see above). Run the script again, or tell Claude which ones.")
    print("Next: `uv run python rag.py build`, then commit data/.")


def _record_texts() -> list[str]:
    import rag

    return [rag.document(k) for k in rag.records()]


if __name__ == "__main__":
    main()
