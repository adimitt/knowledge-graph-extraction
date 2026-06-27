"""
Eval harness for the Q&A engine.

Scores each golden question on retrieval (intent, entity resolution, GraphDB-nonempty,
spoiler safety) and answer quality (key-fact presence, correct refusals) — all deterministic.
Optionally adds an LLM-judge grounding score (--judge). Saves a timestamped result and diffs
against the previous run so scaling changes are measurable / regression-checked.

Run from the app folder:
    PYTHONPATH=. python3 eval/run_eval.py            # deterministic checks
    PYTHONPATH=. python3 eval/run_eval.py --judge    # + LLM grounding score
"""
import os
import re
import sys
import json
import glob
import argparse
import datetime

from qa_engine import QAEngine

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SET = os.path.join(HERE, "eval_set.jsonl")
RESULTS_DIR = os.path.join(HERE, "results")

# Strong, leading-refusal phrases only. Weak/partial markers ("does not provide", "context does
# not", "no specific information") were removed: they false-fire on good answers that merely caveat
# one detail mid-response (e.g. a full scenario list that ends "...the context does not specify X").
REFUSAL_MARKERS = [
    "cannot be answered", "not answerable", "no information about", "no information regarding",
    "there is no information", "no mention of", "there is no mention", "does not appear",
    "is not mentioned", "isn't mentioned", "not possible to determine", "cannot determine",
    "not in the provided context", "no character named", "no character called",
]


def looks_like_refusal(text: str) -> bool:
    t = (text or "").lower()
    return any(m in t for m in REFUSAL_MARKERS)


def structured_chapters(lines):
    """Chapter numbers from STRUCTURED markers only (graph 'Ch10', by-id 'ch11]') — not vector
    prose — so the spoiler check doesn't false-positive on chapter numbers mentioned in summaries."""
    chs = set()
    for l in lines:
        for m in re.findall(r"[Cc]h(\d+)\b", l):
            chs.add(int(m))
    return chs


def evaluate_case(eng, c):
    r = eng.answer(c["q"], chapter_max=c.get("chapter_max"))
    ans = r.get("answer", "")
    ans_l = ans.lower()
    graph = r.get("graph_context", [])
    structured = graph + r.get("entity_summaries", [])

    checks = {}
    if "intent" in c:
        checks["intent"] = (r["intent"] == c["intent"])
    if "entities" in c:
        checks["entities"] = all(e in r["entities"] for e in c["entities"])
    if "graph_nonempty" in c:
        checks["graph_nonempty"] = (len(graph) > 0) == c["graph_nonempty"]
    if "must_include" in c:
        checks["must_include"] = all(k.lower() in ans_l for k in c["must_include"])
    if "any_of" in c:
        checks["any_of"] = any(k.lower() in ans_l for k in c["any_of"])
    if "refuse" in c:
        checks["refuse"] = (looks_like_refusal(ans) == c["refuse"])
    if c.get("chapter_max"):
        over = [ch for ch in structured_chapters(structured) if ch > c["chapter_max"]]
        checks["spoiler_safe"] = (len(over) == 0)

    return {
        "id": c["id"], "q": c["q"], "intent": r["intent"], "entities": r["entities"],
        "graph_lines": len(graph), "raw_graph": (r.get("raw_counts") or {}).get("graph", len(graph)),
        "vector_lines": len(r.get("vector_context", [])),
        "checks": checks, "passed": all(checks.values()), "answer": ans[:300],
    }


def judge(eng, c, res):
    """Optional LLM-as-judge: 1-5 grounding/correctness score."""
    sys_p = ("You grade a Q&A answer for a novel from 1-5 (5=fully correct & grounded, "
             "1=wrong/hallucinated). Reply with ONLY the digit.")
    usr_p = f"QUESTION: {c['q']}\nANSWER: {res['answer']}\nExpected facts/keywords: {c.get('any_of') or c.get('must_include') or ('a refusal' if c.get('refuse') else 'n/a')}\nScore:"
    try:
        out = eng.llm.generate_text(sys_p, usr_p, temperature=0.0)
        m = re.search(r"[1-5]", out)
        return int(m.group()) if m else None
    except Exception:
        return None


def latest_prior_results():
    files = sorted(glob.glob(os.path.join(RESULTS_DIR, "*.json")))
    if not files:
        return None
    return json.load(open(files[-1], encoding="utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default=DEFAULT_SET)
    ap.add_argument("--judge", action="store_true")
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()

    cases = [json.loads(l) for l in open(args.set, encoding="utf-8") if l.strip()]
    eng = QAEngine(os.environ.get("EVAL_OUTPUT_DIR", "data"))
    print(f"graph_on={eng.graph_on}  embeddings_available={eng.vectors.embeddings_available}")
    print(f"running {len(cases)} eval cases\n")

    results = []
    check_tally = {}
    for c in cases:
        res = evaluate_case(eng, c)
        if args.judge:
            res["judge"] = judge(eng, c, res)
        results.append(res)
        for name, ok in res["checks"].items():
            t = check_tally.setdefault(name, [0, 0])
            t[0] += int(ok); t[1] += 1
        flag = "PASS" if res["passed"] else "FAIL"
        fails = [k for k, v in res["checks"].items() if not v]
        extra = f" judge={res.get('judge')}" if args.judge else ""
        print(f"  [{flag}] {res['id']:24} graph={res['raw_graph']:>4}->{res['graph_lines']:<3} "
              f"{'' if res['passed'] else 'failed=' + ','.join(fails)}{extra}")

    npass = sum(r["passed"] for r in results)
    print("\n" + "=" * 70)
    print(f"CASES: {npass}/{len(results)} passed ({100*npass/len(results):.0f}%)")
    print("CHECK PASS-RATES:")
    for name, (ok, tot) in sorted(check_tally.items()):
        print(f"  {name:16} {ok}/{tot} ({100*ok/tot:.0f}%)")
    if args.judge:
        scored = [r["judge"] for r in results if r.get("judge") is not None]
        if scored:
            print(f"  judge(avg 1-5)   {sum(scored)/len(scored):.2f}")

    # Regression diff vs previous run
    prior = latest_prior_results()
    if prior:
        prior_pass = {r["id"]: r["passed"] for r in prior["results"]}
        fixed = [r["id"] for r in results if r["passed"] and not prior_pass.get(r["id"], False)]
        broke = [r["id"] for r in results if not r["passed"] and prior_pass.get(r["id"], True)]
        print("\nREGRESSION vs previous run:")
        print(f"  fixed:   {fixed or '—'}")
        print(f"  BROKE:   {broke or '—'}")

    if not args.no_save:
        os.makedirs(RESULTS_DIR, exist_ok=True)
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join(RESULTS_DIR, f"{ts}.json")
        json.dump({"ts": ts, "cases": len(results), "passed": npass, "results": results},
                  open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        print(f"\nsaved -> {path}")

    eng.close()


if __name__ == "__main__":
    main()
