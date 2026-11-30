"""Patch 9: corpus-grounded mode for the two-stage simulator.

Everything here is gated on USERSIM_GROUNDED=1. With the flag unset the
simulator behaves exactly as the frozen primary system, so the two official
runs per task differ in one controlled respect.

Motivation comes from labelling all 266 human utterances in the training data
with our 10-act taxonomy (label_human_acts.py). Three findings drive three
changes:

1. ACT-CONDITIONED LENGTH. Humans vary utterance length mainly by ACT, not by
   the persona's interaction style:

       reject_with_reason  45.4 words     drill_down    23.0
       initial_query       42.5           check_access  14.9
       add_constraint      32.1           wrap_up       11.3
                                          abandon        7.0

   We were sampling from style-conditioned lognormals (Concise/Elaborate),
   which is very likely why our spread was too narrow (sd 19.8 vs human 26.8).
   Grounded mode fits a lognormal per act from the corpus and falls back to the
   style prior for acts with too few examples.

2. HELPFULNESS-CONDITIONED ACT PRIOR. The corpus records the real user's
   helpful/unhelpful judgement on 262 of 266 agent turns, and it predicts the
   next act sharply:

       after UNHELPFUL (n=45):  reject_with_reason 29%, add_constraint 24%,
                                drill_down 16%, express_frustration 13%,
                                abandon 7%
       after HELPFUL   (n=156): add_constraint 36%, drill_down 36%,
                                check_access 8%, reject_with_reason 8%,
                                abandon 0%

   Stage A now sees the distribution that actually applies, given whether the
   last agent turn was useful. Most teams will leave this signal unused.

3. RETRIEVED HUMAN EXEMPLARS. Stage B is shown three real human utterances of
   the same act (preferring the same interaction style and a similar turn
   position) as style anchors. This grounds the voice in the corpus rather than
   the model's idea of a researcher. Retrieval is lexical over a 266-utterance
   pool -- no embedding dependency, no extra API calls.

Requires human_acts.json from label_human_acts.py. Point at it with
USERSIM_HUMAN_ACTS (default /content/drive/MyDrive/usersim/human_acts.json).

Run after patch8:  python patch9_grounded_mode.py
"""

from pathlib import Path

TS = Path("simulator/src/two_stage_strategy.py")
src = TS.read_text()
changed = []

# --------------------------------------------------------------------------
# 1. The grounding module: pool loading, per-act length fits, priors, retrieval
# --------------------------------------------------------------------------
GROUNDING = '''

# ---------------------------------------------------------------------------
# Corpus grounding (enabled with USERSIM_GROUNDED=1)
# ---------------------------------------------------------------------------

_GROUNDED = os.getenv("USERSIM_GROUNDED", "") == "1"
_HUMAN_ACTS_PATH = os.getenv(
    "USERSIM_HUMAN_ACTS", "/content/drive/MyDrive/usersim/human_acts.json")

_POOL: List[Dict[str, Any]] = []
_ACT_LEN: Dict[str, tuple] = {}      # act -> (mu, sigma) of log word count
_ACT_PRIOR: Dict[str, Dict[str, float]] = {}   # "helpful"/"unhelpful"/"any"


def _load_pool() -> None:
    """Load the labelled human utterances and fit per-act statistics.

    Silently no-ops if the file is missing, so an unconfigured run simply
    behaves like the ungrounded system instead of crashing.
    """
    global _POOL
    if _POOL or not _GROUNDED:
        return
    try:
        _POOL = json.loads(Path(_HUMAN_ACTS_PATH).read_text())
    except Exception as e:
        logger.warning("grounded mode: could not read %s (%s); "
                       "falling back to ungrounded behaviour",
                       _HUMAN_ACTS_PATH, e)
        return

    by_act: Dict[str, List[int]] = {}
    for r in _POOL:
        by_act.setdefault(r["act"], []).append(max(1, int(r["n_words"])))
    for act, lens in by_act.items():
        if len(lens) < 5:            # too few to fit; style prior will be used
            continue
        logs = [math.log(n) for n in lens]
        mu = sum(logs) / len(logs)
        var = sum((x - mu) ** 2 for x in logs) / len(logs)
        _ACT_LEN[act] = (mu, math.sqrt(var) or 0.6)

    for bucket, test in (("helpful", lambda h: h is True),
                         ("unhelpful", lambda h: h is False),
                         ("any", lambda h: True)):
        rows = [r for r in _POOL if test(r.get("prev_agent_helpful"))]
        if not rows:
            continue
        counts: Dict[str, int] = {}
        for r in rows:
            counts[r["act"]] = counts.get(r["act"], 0) + 1
        tot = sum(counts.values())
        _ACT_PRIOR[bucket] = {k: v / tot for k, v in
                              sorted(counts.items(), key=lambda x: -x[1])}

    logger.info("grounded mode: %d human utterances, per-act length fits for %s",
                len(_POOL), sorted(_ACT_LEN))


def _prior_text(prev_helpful: Optional[bool]) -> str:
    """The act distribution observed in the corpus for this situation."""
    _load_pool()
    if not _ACT_PRIOR:
        return ""
    bucket = ("helpful" if prev_helpful is True
              else "unhelpful" if prev_helpful is False else "any")
    dist = _ACT_PRIOR.get(bucket) or _ACT_PRIOR.get("any", {})
    top = list(dist.items())[:6]
    label = {"helpful": "the assistant's last answer was USEFUL",
             "unhelpful": "the assistant's last answer was NOT useful",
             "any": "at this point in a conversation"}[bucket]
    pct = ", ".join(f"{k} {v:.0%}" for k, v in top)
    return (f"In the real human sessions for this task, when {label}, the next "
            f"move was: {pct}. Follow that tendency unless this conversation "
            f"clearly calls for something else.")


def _exemplars(act: str, style: Optional[str], turn_index: int,
               k: int = 3) -> List[str]:
    """Retrieve real human utterances of this act as style anchors.

    Ranked by: same interaction style (persona match) and closeness in turn
    position, since an opening move and a fourth-turn move read differently.
    """
    _load_pool()
    if not _POOL:
        return []
    cand = [r for r in _POOL if r.get("act") == act]
    if len(cand) < k:                       # widen rather than return nothing
        cand = cand + [r for r in _POOL if r.get("act") != act]
    def score(r):
        s = 0.0
        rstyle = (r.get("persona", {}).get("individual_traits", {})
                  .get("interaction_style"))
        if style and rstyle == style:
            s += 2.0
        s -= 0.35 * abs(int(r.get("turn_index", 0)) - turn_index)
        return s
    cand.sort(key=score, reverse=True)
    out, seen = [], set()
    for r in cand:
        t = " ".join(r["text"].split())
        if t[:60] in seen:
            continue
        seen.add(t[:60])
        out.append(t[:400])
        if len(out) >= k:
            break
    return out

'''

if "_GROUNDED" not in src:
    src = src.replace("class TwoStageStrategy",
                      GROUNDING.lstrip("\n") + "\nclass TwoStageStrategy", 1)
    changed.append("grounding module")

# grounding reads a JSON file, so the module needs pathlib
if "from pathlib import Path" not in src:
    src = src.replace("import re\n", "import re\nfrom pathlib import Path\n", 1)
    changed.append("pathlib import")

# --------------------------------------------------------------------------
# 2. Act-conditioned length sampling
# --------------------------------------------------------------------------
old_len = '''    def _target_len(self, style: Optional[str]) -> int:
        mu, sigma = LENGTH_PRIORS.get(style or "_default", LENGTH_PRIORS["_default"])
        return max(3, int(round(math.exp(self.rng.gauss(mu, sigma)))))'''
new_len = '''    def _target_len(self, style: Optional[str], act: Optional[str] = None) -> int:
        """Sample a target word count.

        Grounded mode prefers the per-act lognormal fitted to the human corpus,
        because act explains length far better than interaction style does
        (rejections run ~45 words, wrap-ups ~11). Falls back to the style prior
        for acts with too few examples, and when grounding is off.
        """
        if act:
            _load_pool()
            fit = _ACT_LEN.get(act)
            if fit:
                mu, sigma = fit
                return max(3, int(round(math.exp(self.rng.gauss(mu, sigma)))))
        mu, sigma = LENGTH_PRIORS.get(style or "_default", LENGTH_PRIORS["_default"])
        return max(3, int(round(math.exp(self.rng.gauss(mu, sigma)))))'''
if old_len in src:
    src = src.replace(old_len, new_len)
    changed.append("act-conditioned length")

# --------------------------------------------------------------------------
# 3. Stage B: sample length by act, and show retrieved exemplars
# --------------------------------------------------------------------------
old_b = '''        style = getattr(persona.individual_traits, "interaction_style", None)
        n_words = self._target_len(style)'''
new_b = '''        style = getattr(persona.individual_traits, "interaction_style", None)
        act = state.get("next_act")
        n_words = self._target_len(style, act)
        _ex = _exemplars(act, style, len(history) // 2) if _GROUNDED else []'''
if old_b in src:
    src = src.replace(old_b, new_b)
    changed.append("Stage B length by act")

old_rule_anchor = '''- Write ONLY the next chat message, nothing else.'''
new_rule_anchor = '''- Write ONLY the next chat message, nothing else.
{_exemplar_block(_ex)}'''
if old_rule_anchor in src and "_exemplar_block" not in src:
    src = src.replace(old_rule_anchor, new_rule_anchor, 1)
    helper = '''

def _exemplar_block(examples: List[str]) -> str:
    """Render retrieved human utterances as style anchors for Stage B.

    Shown as evidence of how real people phrase this move -- deliberately not
    as text to reuse, since copying would inflate similarity scores without
    improving realism.
    """
    if not examples:
        return ""
    lines = "\\n".join(f"  * {e}" for e in examples)
    return ("- Here is how REAL users in this study phrased this same move:\\n"
            f"{lines}\\n"
            "  Match their register, directness and rhythm -- their typos and "
            "bluntness too. Do NOT copy their wording or their subject matter; "
            "write about MY need.")

'''
    src = src.replace("class TwoStageStrategy", helper.lstrip("\n") + "\nclass TwoStageStrategy", 1)
    changed.append("exemplar block in Stage B")

# --------------------------------------------------------------------------
# 4. Stage A: corpus act prior conditioned on the last agent turn
# --------------------------------------------------------------------------
old_a = '''{_TASK_NOTE()}'''
new_a = '''{_TASK_NOTE()}
{_prior_text(self.last_helpful) if _GROUNDED else ""}'''
if old_a in src and "_prior_text(self.last_helpful)" not in src:
    src = src.replace(old_a, new_a, 1)
    changed.append("corpus act prior in Stage A")

# track the last agent turn's helpfulness (set by the simulator when known)
if "self.last_helpful" not in src.split("def _plan")[0]:
    src = src.replace("        self.frustration: float = 0.0",
                      "        self.frustration: float = 0.0\n"
                      "        # set from the corpus/API annotation when available;\n"
                      "        # None means unknown (e.g. conversation start)\n"
                      "        self.last_helpful: Optional[bool] = None", 1)
    src = src.replace("        self.frustration = 0.0",
                      "        self.frustration = 0.0\n        self.last_helpful = None", 1)
    changed.append("last_helpful state")

TS.write_text(src)
print("patched:", ", ".join(changed) if changed else "nothing (already applied?)")
