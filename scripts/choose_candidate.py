"""Apply the LOG-011 selection rule, rules 1 and 2, as soon as their inputs exist (LOG-012).

Inputs (JSON summaries written by the reports):
  runs/eval/cond/summary.json   t3: E3b, E4          (rule 1 -> c4_unc_t3tt_s0)
  runs/eval/lang/summary.json   drop t3_tr_s0|both vs t0_s0|both   (rule 2, first part)
  runs/o1/summary.json          t3: b               (rule 2, second part)
A missing input counts as not holding (LOG-011). Rule 3 (C1 from the detach / drift results)
needs round-1 results and is applied by decide_round1.py when slot 1 decides (LOG-012).
Writes runs/pilot2/candidate.json: {"item": <item or null>, "rule": 1 | 2 | null, "inputs": {...}}.
  python scripts/choose_candidate.py
"""
import json
import os
import time


def get(path):
    return json.load(open(path)) if os.path.exists(path) else None


cond, lang, o1 = get("runs/eval/cond/summary.json"), get("runs/eval/lang/summary.json"), get("runs/o1/summary.json")
c3 = (cond or {}).get("t3", {})
r1 = bool(c3.get("E3b")) and bool(c3.get("E4"))
drop = (lang or {}).get("drop", {})
lang_ok = ("t3_tr_s0|both" in drop and "t0_s0|both" in drop and drop["t3_tr_s0|both"] <= drop["t0_s0|both"] - 10)
o1b = bool((o1 or {}).get("t3", {}).get("b"))
r2 = lang_ok or o1b
item, rule = ("c4_unc_t3tt_s0", 1) if r1 else ("c3_langc_t3tr_s0", 2) if r2 else (None, None)
out = {"decided": time.strftime("%Y-%m-%d %H:%M"), "item": item, "rule": rule,
       "inputs": {"cond_t3": c3 or None, "lang_drop_t3_both": drop.get("t3_tr_s0|both"), "lang_drop_t0_both": drop.get("t0_s0|both"),
                  "o1_t3_b": o1b, "missing": [n for n, v in (("cond", cond), ("lang", lang), ("o1", o1)) if v is None]}}
os.makedirs("runs/pilot2", exist_ok=True)
json.dump(out, open("runs/pilot2/candidate.json", "w"), indent=1)
print(json.dumps(out, indent=1))
