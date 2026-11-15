"""Patch 9: split corpus grounding into independently switchable mechanisms.

Why
---
The grounded run (sviyer_grounded2) was clean -- 0 failures, 64/64 non-fallback,
63 unique -- but distributionally WORSE than the ungrounded system:

                  ungrounded   grounded   humans
  mean words          29.0       24.0      31.5
  median              23.5       19.5      26
  sd                  18.3       15.9      26.8
  question rate       0.41       0.66      0.41

The act mix explains it: drill_down 59% and reject_with_reason 53% of acts, vs
23.7% and 9.8% in the corpus. Those two acts carry the highest question rate
(drill_down 0.59) and drill_down is short (23 words), so the length and
question-rate drift are downstream of act collapse, not separate faults.

Three mechanisms were switched on together, so the run cannot say which caused
it. This patch gives each its own flag so they can be ablated:

  USERSIM_ACT_PRIOR=1   show Stage A the corpus act distribution, conditioned
                        on whether the previous agent turn was rated helpful
  USERSIM_EXEMPLARS=1   retrieve real human utterances of the chosen act and
                        show them to Stage B as style anchors
  USERSIM_ACT_LEN=1     sample the target word count from the per-act lognormal
                        fitted to the corpus, instead of the persona-style one

USERSIM_GROUNDED=1 still works and turns on all three, so the run already
submitted stays reproducible.

Suggested ablation (one debug run each, Task 1, compared against run 8):
  A  USERSIM_EXEMPLARS=1                  exemplars alone
  B  USERSIM_ACT_PRIOR=1                  act prior alone
  C  USERSIM_EXEMPLARS=1 USERSIM_ACT_LEN=1   the two that target length/voice

Run after patch8:  python patch9_split_grounding.py
"""

from pathlib import Path

TS = Path("simulator/src/two_stage_strategy.py")
src = TS.read_text()
changed = []

old = '''_GROUNDED = os.getenv("USERSIM_GROUNDED", "") == "1"'''
new = '''def _flag(name: str, default: bool = False) -> bool:
    v = os.getenv(name)
    return default if v is None else v == "1"


# PATCH9: USERSIM_GROUNDED remains the master switch (it is what the
# sviyer_grounded2 run used), but each mechanism can now be toggled on its own
# so the act collapse it produced can be attributed to one of them.
_GROUNDED = os.getenv("USERSIM_GROUNDED", "") == "1"
_ACT_PRIOR_ON = _flag("USERSIM_ACT_PRIOR", _GROUNDED)
_EXEMPLARS_ON = _flag("USERSIM_EXEMPLARS", _GROUNDED)
_ACT_LEN_ON = _flag("USERSIM_ACT_LEN", _GROUNDED)
_ANY_GROUNDING = _ACT_PRIOR_ON or _EXEMPLARS_ON or _ACT_LEN_ON'''

if old in src and "PATCH9" not in src:
    src = src.replace(old, new)
    changed.append("independent flags")

# the pool must load if ANY mechanism needs it
src = src.replace("    if _POOL or not _GROUNDED:\n        return",
                  "    if _POOL or not _ANY_GROUNDING:\n        return")

# gate each use site on its own flag
if "{_prior_text(self.last_helpful) if _GROUNDED else \"\"}" in src:
    src = src.replace('{_prior_text(self.last_helpful) if _GROUNDED else ""}',
                      '{_prior_text(self.last_helpful) if _ACT_PRIOR_ON else ""}')
    changed.append("act prior gated")

if "if _GROUNDED else []" in src:
    src = src.replace(
        "_ex = _exemplars(act, style, len(history) // 2) if _GROUNDED else []",
        "_ex = _exemplars(act, style, len(history) // 2) if _EXEMPLARS_ON else []")
    changed.append("exemplars gated")

# per-act length: only consult the fitted table when that flag is on
old_len = """        if act:
            _load_pool()
            fit = _ACT_LEN.get(act)"""
new_len = """        if act and _ACT_LEN_ON:
            _load_pool()
            fit = _ACT_LEN.get(act)"""
if old_len in src:
    src = src.replace(old_len, new_len)
    changed.append("per-act length gated")

# log which mechanisms are live, so every log says what produced it
old_log = '''    logger.info("grounded mode: %d human utterances, per-act length fits for %s",
                len(_POOL), sorted(_ACT_LEN))'''
new_log = '''    logger.info("grounded mode: %d human utterances, per-act length fits for %s",
                len(_POOL), sorted(_ACT_LEN))
    logger.info("grounding mechanisms -> act_prior=%s exemplars=%s act_len=%s",
                _ACT_PRIOR_ON, _EXEMPLARS_ON, _ACT_LEN_ON)'''
if old_log in src:
    src = src.replace(old_log, new_log)
    changed.append("mechanism logging")

TS.write_text(src)
print("patched:", ", ".join(changed) if changed else "nothing (already applied?)")
