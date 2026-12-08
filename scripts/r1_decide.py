"""Round-1 choice (LOG-066). CPU. Applies the rules registered in LOG-066 to the reports available after the
direction-B gate, the per-step ceiling and S4, and writes runs/r1/choice.txt; the round-1 jobs read it.
  (R1-B)     the direction-B gate passes (runs/eval/bgate/report.txt)
  (R1-BCONF) seed-1 confirmation of direction B: run iff (R1-B)
  (R1-STOP)  per-step selection stops iff (CEIL) G_step < +3
  (R1-D3)    run iff B does not pass, S5 holds, G_step >= +3, max(predicted gain prog2, prog3) >= +3 and above prog1's;
             H = 20 if prog2's prediction >= prog3's, else 30
  (R1-BD3)   run iff B does not pass, S5 holds, G_step >= +3, (CRIT) AUC >= 0.60 and (CRIT-S6) predicted gain >= +3;
             theta = the ceiling report's theta
  (R1-D4)    (LOG-067) run iff B does not pass and S4 holds; theta = 75th percentile of the finite per-call errors of
             the W1 run (runs/eval/w1/t3_tt_s0/plus/*/fslog)
  (R1-D1)    (LOG-067) run iff B does not pass, G_step >= +3 and S1 or S2 does not hold
  (R1-NEXT)  for 2026-12-11 (with the user): D2 if S3 does not hold; nothing else is started automatically.
LOG-070: run three times, python scripts/r1_decide.py [initial | b1 | r]: before the seed-1 confirmation, after it
(job r1_redecide_b1) and after the R1-R4 runs (job r1_redecide_r). Each run rewrites choice.txt from the files then
available. The designs (D3, B + direction 3, D4, D1 and, through r1_common.d2_indicated, D2) are enabled
("(R1-DESIGNS) run: yes") iff the direction-B gate does not pass; or it passes and the seed-1 gate does not pass (or
is not complete) [stage b1, r]. If both pass, the reasoning line is confirmed (LOG-063) and the designs are not run;
R1-R4 then decide only the name, and a failed claim gets a targeted next step designed with the author (not D1-D4).
(R1-RCHECK) run: yes iff the direction-B gate and the seed-1 gate both pass."""
import glob
import json
import sys

import numpy as np

from r1_common import CHOICE, R1, b1_confirmed, b_gate_state, line_has, line_value, r_checks

R1.mkdir(parents=True, exist_ok=True)
L = []
stage = sys.argv[1] if len(sys.argv) > 1 else "initial"
assert stage in ("initial", "b1", "r"), stage
b_known, b_pass = b_gate_state()
L.append(f"(R1-B) direction-B gate passes: {'yes' if b_pass else ('no' if b_known else 'unknown (no report)')}")
L.append(f"(R1-BCONF) run: {'yes' if b_pass else 'no'}")
c1 = b1_confirmed() if b_pass and stage != "initial" else None
rc_run = bool(b_pass and c1)
L.append(f"(R1-RCHECK) run: {'yes' if rc_run else 'no'}")
name = r_checks()[0]["NAME"] if rc_run and stage == "r" else None
if not b_known:
    designs, dwhy = False, "no direction-B gate report"
elif not b_pass:
    designs, dwhy = True, "the direction-B gate does not pass"
elif stage == "initial":
    designs, dwhy = False, "the direction-B gate passes; its seed-1 confirmation comes first"
elif not c1:
    designs, dwhy = True, ("the seed-1 gate does not pass" if c1 is False else "the seed-1 gate is not complete")
elif stage == "b1":
    designs, dwhy = False, "seeds 0 and 1 pass (confirmed); R1-R4 come next"
else:  # stage r: confirmed; R1-R4 decide only the name (LOG-070 Section 2, as amended on 2026-12-08)
    designs, dwhy = False, ("confirmed; " + ("named reasoning" if name else
                            "R1-R4 give 'verification'; the next step targets the failed claim (with the author)"
                            if name is False else "R1-R4 not complete"))
L.append(f"(R1-DESIGNS) run: {'yes' if designs else 'no'} ({dwhy}; stage {stage})")
try:
    c = json.load(open(R1 / "ceiling.json"))
except (OSError, ValueError):
    c = {"complete": False}
s5 = line_has("runs/spec/b_report.txt", "(S5)", "holds")
if c.get("complete"):
    G = c["G_step"]
    L.append(f"(R1-STOP) per-step selection stops: {'yes' if G < 3 else 'no'} (G_step {G:+.1f})")
    p1, p2, p3 = (c[f"S6_prog{h}"]["pred"] for h in (1, 2, 3))
    best = 20 if p2 >= p3 else 30
    pb = max(p2, p3)
    ok = designs and s5 and G >= 3 and pb >= 3 and pb > p1
    why = (f"designs not enabled" if not designs else "S5 not shown" if not s5 else "G_step < +3" if G < 3 else
           f"predicted 2 s {p2:+.1f} / 3 s {p3:+.1f} vs 1 s {p1:+.1f}")
    L.append(f"(R1-D3) run: yes H={best}" if ok else f"(R1-D3) run: no ({why})")
    ok = designs and s5 and G >= 3 and c["auc_m"] >= 0.60 and c["pred_hi"] >= 3
    why = ("designs not enabled" if not designs else "S5 not shown" if not s5 else "G_step < +3" if G < 3 else
           f"CRIT AUC {c['auc_m']:.3f}, CRIT-S6 predicted {c['pred_hi']:+.1f}")
    L.append(f"(R1-BD3) run: yes theta={c['theta']:.6f}" if ok else f"(R1-BD3) run: no ({why})")
else:
    L.append("(R1-STOP) unknown (the ceiling is not complete)")
    L.append("(R1-D3) run: no (the ceiling is not complete)")
    L.append("(R1-BD3) run: no (the ceiling is not complete)")
s4 = line_value("runs/spec/s4.txt", "(S4)")
s4_holds = bool(s4 and "holds" in s4)
s1 = line_has("runs/spec/s1/report.txt", "(S1)", "holds")
s2 = line_has("runs/spec/b_report.txt", "(S2)", "holds")
s3 = line_has("runs/spec/b_report.txt", "(S3a)", "holds") and not line_has("runs/spec/b_report.txt", "(S3b)", "not shown")
errs = [np.load(f)["err"].ravel() for f in glob.glob("runs/eval/w1/t3_tt_s0/plus/*/fslog/c*.npz")]
errs = np.concatenate(errs) if errs else np.array([])
errs = errs[np.isfinite(errs)]
if designs and s4_holds and errs.size:
    L.append(f"(R1-D4) run: yes theta={float(np.percentile(errs, 75)):.6f}")
else:
    L.append("(R1-D4) run: no (" + ("designs not enabled" if not designs else "S4 not shown" if not s4_holds
                                    else "no W1 logs") + ")")
g_ok = bool(c.get("complete") and c["G_step"] >= 3)
if designs and g_ok and not (s1 and s2):
    L.append("(R1-D1) run: yes")
else:
    L.append("(R1-D1) run: no (" + ("designs not enabled" if not designs else "G_step < +3 or no ceiling" if not g_ok
                                    else "S1 and S2 hold") + ")")
nxt = []
if not s3:
    nxt.append("D2 (S3 not shown)")
L.append("(R1-NEXT) for 2026-12-11: " + (", ".join(nxt) if nxt else "none indicated by the specs"))
CHOICE.write_text("\n".join(L) + "\n")
print(CHOICE.read_text(), end="")
