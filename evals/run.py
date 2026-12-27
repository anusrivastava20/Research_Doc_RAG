"""Score the app on the golden set: python -m evals.run

Calls the real models, so each run costs a small amount. Exits with 1 if a target is missed.
"""
import json
import sys

import psycopg

from app import config, rag
from app.logs import log, request_id, setup

TARGETS = {"retrieval": 0.9, "correct": 0.85, "refusal": 0.9}


def includes(answer, options):
    return any(o.lower() in answer.lower() for o in options.split("|"))


def main():
    setup()
    lines = (config.ROOT / "evals" / "golden.jsonl").read_text().splitlines()
    cases = [json.loads(line) for line in lines if line.strip()]
    scores, cost = {name: [] for name in TARGETS}, 0.0
    with psycopg.connect(config.DATABASE_URL, autocommit=True) as conn:
        for n, case in enumerate(cases, 1):
            request_id.set(f"eval-{n}")
            log.info("case %d/%d: %s", n, len(cases), case["question"])
            result = rag.answer(conn, case["question"])
            cost += result["cost_usd"]
            if case.get("answerable", True):
                texts = conn.execute("SELECT content FROM chunks WHERE id = ANY(%s)", (result["chunk_ids"],))
                found = any(case["source_text"].lower() in " ".join(t.split()).lower() for (t,) in texts)
                right = result["status"] == "answered" and all(
                    includes(result["answer"], o) for o in case["must_include"])
                scores["retrieval"].append(found)
                scores["correct"].append(right)
                ok = found and right
            else:
                ok = result["status"] == "not_found"
                scores["refusal"].append(ok)
            log.debug("status=%s expected=%s", result["status"],
                      case["must_include"] if case.get("answerable", True) else "not_found")
            print("PASS" if ok else "FAIL", "|", case["question"], "|", result["answer"][:120].replace("\n", " "))
    missed = False
    for name, values in scores.items():
        if values:
            rate = sum(values) / len(values)
            missed |= rate < TARGETS[name]
            print(f"{name}: {sum(values)}/{len(values)} = {rate:.0%} (target {TARGETS[name]:.0%})")
    print(f"cost of this run: ${cost:.4f}")
    return missed


if __name__ == "__main__":
    sys.exit(main())
