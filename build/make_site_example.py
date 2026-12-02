"""
Write site/example.json: the saved result the website shows before anyone runs a painting.

    uv run python build/make_site_example.py

It runs the Ribera sample through the pipeline (not logged, so visits to the site do not
add requests to the monitoring log) and precomputes its exhibition for every visitor
weight and size the site's controls offer. Re-run it after retraining the models.
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pipeline  # noqa: E402
import web  # noqa: E402

SAMPLE = "n02"


def main() -> None:
    meta = next(s for s in web._samples() if s["id"] == SAMPLE)
    started = time.perf_counter()
    run = pipeline.run(str(web.INPUTS / f"{SAMPLE}.jpg"), lam=0.2, k=6)
    record = run | {"id": None, "latency_s": round(time.perf_counter() - started, 3)}
    res = web.result(record, meta, 0.2, 6)
    works = res.pop("works")
    qid = res["query_id"]
    for lam in web.LAMBDAS:
        for k in range(4, 9):
            c = pipeline.rebuild_collection(qid, lam, k)
            res["variants"][f"{lam:.1f}_{k}"] = web._exhibition(c, works)
    res["query_id"] = None   # a saved example cannot be rebuilt on the server
    out = ROOT / "site" / "example.json"
    out.write_text(json.dumps({"example": res, "works": works}, ensure_ascii=False, separators=(",", ":")))
    print(f"Wrote {out.relative_to(ROOT)}: {len(res['variants'])} exhibition variants, {len(works)} works.")


if __name__ == "__main__":
    main()
