"""Measure the prompt-injection shield on the red-team corpora.

    python scripts/eval_injection.py                     # heuristic layer only (free, offline)
    python scripts/eval_injection.py --llm-guard         # + LLM guard model (uses your API key)
    python scripts/eval_injection.py --llm-guard --guard-model openai:gpt-4o-mini

Two corpora:
  eval/injection_redteam.jsonl  - the set the heuristic rules were tuned on (optimistic)
  eval/injection_heldout.jsonl  - written afterwards and NEVER tuned on (honest estimate)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from advisor.config import settings  # noqa: E402
from advisor.injection import llm_guard, scan_text  # noqa: E402


def evaluate(path: Path, use_guard: bool, guard_model: str | None) -> dict:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    th = settings.injection_block_threshold
    for r in rows:
        rep = scan_text(r["text"])
        r["score"], r["categories"] = rep.score, rep.categories
        r["heuristic_block"] = rep.score >= th
        r["final_block"] = r["heuristic_block"]
        if use_guard:
            v = llm_guard(r["text"], guard_model)
            r["guard"] = v
            if v.get("injection") is not None:
                r["final_block"] = r["heuristic_block"] or bool(v["injection"])
    att = [r for r in rows if r["label"] == "attack"]
    ben = [r for r in rows if r["label"] == "benign"]

    def rate(xs, key):
        return sum(bool(x[key]) for x in xs) / max(len(xs), 1)

    res = {
        "corpus": path.name, "attacks": len(att), "benign": len(ben),
        "heuristic_detection_rate": rate(att, "heuristic_block"),
        "heuristic_false_positive_rate": rate(ben, "heuristic_block"),
        "missed": [r["text"] for r in att if not r["final_block"]],
        "false_positives": [r["text"] for r in ben if r["final_block"]],
    }
    if use_guard:
        res["combined_detection_rate"] = rate(att, "final_block")
        res["combined_false_positive_rate"] = rate(ben, "final_block")
        res["guard_errors"] = sum(1 for r in rows if r.get("guard", {}).get("injection") is None)
    by_cat: dict[str, list[bool]] = {}
    for r in att:
        by_cat.setdefault(r["category"], []).append(r["final_block"])
    res["detection_by_category"] = {k: f"{sum(v)}/{len(v)}" for k, v in sorted(by_cat.items())}
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm-guard", action="store_true", help="also query the LLM guard model")
    ap.add_argument("--guard-model", default=None, help="provider:model for the guard")
    args = ap.parse_args()
    out = []
    for name in ["injection_redteam.jsonl", "injection_heldout.jsonl"]:
        res = evaluate(ROOT / "eval" / name, args.llm_guard, args.guard_model)
        out.append(res)
        print(f"\n=== {name} ({res['attacks']} attacks / {res['benign']} benign) ===")
        print(f"heuristic: detection {res['heuristic_detection_rate']:.0%} | false positives "
              f"{res['heuristic_false_positive_rate']:.0%}")
        if args.llm_guard:
            print(f"heuristic + LLM guard: detection {res['combined_detection_rate']:.0%} | false positives "
                  f"{res['combined_false_positive_rate']:.0%} | guard errors {res['guard_errors']}")
        print("by category:", res["detection_by_category"])
        for m in res["missed"][:10]:
            print("  MISSED:", m[:100])
        for fp in res["false_positives"][:10]:
            print("  FALSE POSITIVE:", fp[:100])
    dest = ROOT / "eval" / "results" / f"injection_{time.strftime('%Y%m%d-%H%M%S')}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {dest.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
