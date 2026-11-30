"""TwoStageStrategy: internal-state-then-surface user simulation.

Design rationale (vs. baseline LLMStrategy):
1. ROLE INVERSION: the LLM generates the *assistant* turn by nature. We
   present the agent's messages as `user` and the simulated user's past
   messages as `assistant`, so the model's native "my turn" position
   coincides with the human role. The baseline has this backwards.
2. TWO STAGES: Stage A maintains hidden user state (criteria coverage,
   frustration, dialogue-act plan, stop decision) as JSON. Stage B renders
   a short, human-messy utterance for the chosen act, conditioned on
   persona traits.
3. STOPPING: Stage A owns `done` + `outcome`. Training data (64 sessions):
   median 4 user turns/session, p90 = 6 — humans stop EARLY.
4. ANTI-PERFECTION: target length sampled from lognormals FITTED on the
   official training data; post-processing strips model-speak.
5. SAFE FALLBACK: failures emit a plausible human utterance, never an
   apology string.
"""

import json
import os
import logging
import math
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from litellm import completion

from simulator.src.response_strategies import ResponseStrategy
from simulator.src.scenario import Persona, Scenario

logger = logging.getLogger(__name__)

ACTS = [
    "initial_query",      # open the conversation with the core need
    "add_constraint",     # reveal a requirement not yet stated
    "drill_down",         # ask for details on one suggested item
    "reject_with_reason", # dismiss suggestion(s), say why
    "clarify_agent",      # ask the agent to explain/disambiguate its answer
    "answer_agent",       # respond to a question the agent asked
    "check_access",       # licensing / availability / size / format
    "express_frustration",# short displeasure + reformulation
    "wrap_up",            # satisfied; closing move
    "abandon",            # unsatisfied; giving up
]

# Human-length priors FITTED on official training data (64 sessions, 266 user
# utterances, final_dataset_curation_v1): lognormal (mu, sigma) of word counts.
# First user turn is systematically longer (median 33w vs 26w overall).
LENGTH_PRIORS = {
    "Concise":   (3.07, 0.84),  # median ~21 words
    "Elaborate": (3.23, 0.76),  # median ~29 words
    "_default":  (3.17, 0.80),  # median ~24 words
}
FIRST_TURN_BOOST = 1.3  # opening utterances run ~30% longer in human data

# Keys match the training data's frustration vocabulary. Training data:
# median 4 user turns/session (p90=6); 24% of agent responses rated
# unhelpful — stopping should engage early, not linger.
FRUSTRATION_STEP = {
    "Very quickly": 0.34, "Quickly": 0.26, "Moderately quickly": 0.18,
    "Not very quickly": 0.10, "Slowly": 0.12, "Very slowly": 0.07,
    "_default": 0.18,
}

FALLBACKS = [
    "hmm, can you show me a few more options?",
    "ok - anything else along those lines?",
    "not quite what I meant, can you try again?",
]


def _persona_brief(persona: Persona, scenario: Scenario) -> str:
    """Compact persona description for prompts."""
    gi, tr = persona.general_info, persona.individual_traits
    pgi = scenario.persona_goal_interaction
    bits = []
    if getattr(gi, "highest_education", None):
        bits.append(f"education: {gi.highest_education}")
    if getattr(gi, "proficiency_in_english", None):
        bits.append(f"English: {gi.proficiency_in_english}")
    if getattr(gi, "tools_used_for_dataset_search", None):
        bits.append("usually searches via " + ", ".join(gi.tools_used_for_dataset_search[:3]))
    if getattr(tr, "interaction_style", None):
        bits.append(f"interaction style: {tr.interaction_style}")
    if getattr(tr, "frustration_threshold", None):
        bits.append(f"gets frustrated: {tr.frustration_threshold}")
    if getattr(pgi, "domain_familiarity", None):
        bits.append(f"domain familiarity: {pgi.domain_familiarity}")
    if getattr(pgi, "known_datasets", None):
        bits.append("already knows datasets: " + ", ".join(map(str, pgi.known_datasets)))
    return "; ".join(bits) or "no persona details"


def _TASK_NOTE() -> str:
    """Stopping guidance differs by task.

    Task 2 drives a whole conversation and must decide when to stop; the human
    median is about 4 user turns. Task 1 predicts one utterance from a history
    truncated mid-conversation, so 'this has gone on a while' is not a reason to
    close out -- the human usually asked something else next.
    """
    task = os.getenv("USERSIM_TASK", "next_utterance_prediction")
    if task == "end_to_end_conversation_generation":
        # PATCH12: the old wording ("wrap up once 2-3 promising datasets are
        # identified") was satisfied by the agent's FIRST reply, since every
        # agent here opens with a list of candidates. Result: median 3 turns
        # and 32.5% wrap_up. Humans take 4 as a median, with p90 = 6.
        return ("Note: real users on this task typically take 4 user turns, and "
                "often 5 or 6. A list of candidate datasets in the assistant's "
                "FIRST reply is a starting point, not a result -- real users "
                "then check licensing, size, format or coverage, or ask for "
                "detail on specific items, before closing out.")
    return ("Note: this is the MIDDLE of a conversation. Predict what this "
            "person typed next. Length of the history so far is NOT a reason "
            "to wrap up -- only wrap up if the history itself shows the goal "
            "is already met or clearly unreachable.")


# ---------------------------------------------------------------------------
# Corpus grounding (enabled with USERSIM_GROUNDED=1)
# ---------------------------------------------------------------------------

def _flag(name: str, default: bool = False) -> bool:
    v = os.getenv(name)
    return default if v is None else v == "1"


# PATCH9: USERSIM_GROUNDED remains the master switch (it is what the
# sviyer_grounded2 run used), but each mechanism can now be toggled on its own
# so the act collapse it produced can be attributed to one of them.
_GROUNDED = os.getenv("USERSIM_GROUNDED", "") == "1"
_ACT_PRIOR_ON = _flag("USERSIM_ACT_PRIOR", _GROUNDED)
_EXEMPLARS_ON = _flag("USERSIM_EXEMPLARS", _GROUNDED)
_ACT_LEN_ON = _flag("USERSIM_ACT_LEN", _GROUNDED)
_ANY_GROUNDING = _ACT_PRIOR_ON or _EXEMPLARS_ON or _ACT_LEN_ON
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
    if _POOL or not _ANY_GROUNDING:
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
    logger.info("grounding mechanisms -> act_prior=%s exemplars=%s act_len=%s",
                _ACT_PRIOR_ON, _EXEMPLARS_ON, _ACT_LEN_ON)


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


def _exemplar_block(examples: List[str]) -> str:
    """Render retrieved human utterances as style anchors for Stage B.

    Shown as evidence of how real people phrase this move -- deliberately not
    as text to reuse, since copying would inflate similarity scores without
    improving realism.
    """
    if not examples:
        return ""
    lines = "\n".join(f"  * {e}" for e in examples)
    return ("- Here is how REAL users in this study phrased this same move:\n"
            f"{lines}\n"
            "  Match their register, directness and rhythm -- their typos and "
            "bluntness too. Do NOT copy their wording or their subject matter; "
            "write about MY need.")


class TwoStageStrategy(ResponseStrategy):
    """Plan (hidden state) then realize (surface utterance)."""

    def __init__(self, model: str, api_base: Optional[str] = None,
                 temperature_plan: float = 0.3, temperature_realize: float = 0.9,
                 seed: Optional[int] = None):
        self.model = model
        self.api_base = api_base
        self.t_plan = temperature_plan
        self.t_real = temperature_realize
        self.rng = random.Random(seed)
        self.frustration: float = 0.0
        # set from the corpus/API annotation when available;
        # None means unknown (e.g. conversation start)
        self.last_helpful: Optional[bool] = None
        self.last_state: Dict[str, Any] = {}

    # ------------------------------------------------------------------ utils

    def _call_with_retry(self, kwargs, attempts: int = 4):
        """Call the LLM, retrying on rate limits and transient overloads.

        Providers return 429 (quota) and 503 (model busy). The 429 body often
        carries a retryDelay; honour it when present, otherwise back off
        exponentially. Raising after the last attempt lets generate_response
        fall back to a human-plausible string rather than crashing the run.
        """
        import time, re as _re
        last = None
        for i in range(attempts):
            try:
                return completion(**kwargs)
            except Exception as e:  # litellm maps these to RateLimitError etc.
                last = e
                msg = str(e)
                if not any(s in msg for s in ("429", "503", "RateLimit",
                                              "Overloaded", "UNAVAILABLE")):
                    raise
                m = _re.search(r'"?retryDelay"?:?\s*"?(\d+(?:\.\d+)?)s', msg)
                wait = float(m.group(1)) + 1 if m else min(2 ** i * 5, 60)
                logger.warning(
                    f"LLM transient error (attempt {i+1}/{attempts}); "
                    f"sleeping {wait:.0f}s"
                )
                time.sleep(wait)
        raise last


    def _call_with_retry(self, kwargs, attempts: int = 4):
        """Call the LLM, retrying on rate limits and transient overloads.

        Providers return 429 (quota) and 503 (model busy). The 429 body often
        carries a retryDelay; honour it when present, otherwise back off
        exponentially. Raising after the last attempt lets generate_response
        fall back to a human-plausible string rather than crashing the run.
        """
        import time, re as _re
        last = None
        for i in range(attempts):
            try:
                return completion(**kwargs)
            except Exception as e:  # litellm maps these to RateLimitError etc.
                last = e
                msg = str(e)
                if not any(s in msg for s in ("429", "503", "RateLimit",
                                              "Overloaded", "UNAVAILABLE")):
                    raise
                m = _re.search(r'"?retryDelay"?:?\s*"?(\d+(?:\.\d+)?)s', msg)
                wait = float(m.group(1)) + 1 if m else min(2 ** i * 5, 60)
                logger.warning(
                    f"LLM transient error (attempt {i+1}/{attempts}); "
                    f"sleeping {wait:.0f}s"
                )
                time.sleep(wait)
        raise last

    def _chat(self, messages: List[Dict[str, str]], temperature: float,
              force_json: bool = False) -> str:
        kwargs: Dict[str, Any] = dict(
            model=self.model, messages=messages, temperature=temperature,
            # PATCH4: Gemini 3 spends this budget on internal reasoning tokens
            # before emitting visible text, so 500 truncated every Stage B
            # utterance mid-word (run #4: max 19 words, "?" cut off). Length is
            # controlled by the word-count cap in _realize, not by this.
            max_tokens=int(os.getenv("USERSIM_MAX_TOKENS", "4096")),
        )
        if self.api_base:
            kwargs["api_base"] = self.api_base
        if force_json:
            kwargs["response_format"] = {"type": "json_object"}
        resp = self._call_with_retry(kwargs)
        return resp.choices[0].message.content or ""

    @staticmethod
    def _clean(text: str) -> str:
        """Strip model-speak: think tags, markdown structure, wrapping quotes."""
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
        text = re.sub(r"^#+\s.*$", "", text, flags=re.M)           # headers
        text = re.sub(r"^\s*[-*\u2022]\s+", "", text, flags=re.M)  # bullets
        text = text.strip().strip('"\u201c\u201d').strip()
        text = re.sub(r"\n{2,}", "\n", text)
        # PATCH3: drop lines that discuss the conversation rather than being a
        # turn in it (run #3 leaked "...as the model response to something
        # prior, but then the user turn is").
        meta = re.compile(
            r"(model response|the user turn|as the assistant|previous turn|"
            r"in this conversation|the prompt|I should|let me write)",
            re.I)
        kept = [ln for ln in text.split("\n") if ln.strip() and not meta.search(ln)]
        text = "\n".join(kept).strip() if kept else ""
        return text

    def _target_len(self, style: Optional[str], act: Optional[str] = None) -> int:
        """Sample a target word count.

        Grounded mode prefers the per-act lognormal fitted to the human corpus,
        because act explains length far better than interaction style does
        (rejections run ~45 words, wrap-ups ~11). Falls back to the style prior
        for acts with too few examples, and when grounding is off.
        """
        if act and _ACT_LEN_ON:
            _load_pool()
            fit = _ACT_LEN.get(act)
            if fit:
                mu, sigma = fit
                return max(3, int(round(math.exp(self.rng.gauss(mu, sigma)))))
        mu, sigma = LENGTH_PRIORS.get(style or "_default", LENGTH_PRIORS["_default"])
        return max(3, int(round(math.exp(self.rng.gauss(mu, sigma)))))

    def _inverted_history(self, conversation_history: List[Dict[str, str]],
                          agent_utterance: Optional[str]) -> List[Dict[str, str]]:
        """Agent -> user role, simulated user -> assistant role. Accepts both
        {role, content} and platform {role, parts:[{text}]} message shapes."""
        out = []
        for m in conversation_history or []:
            role = m.get("role", "")
            content = m.get("content") or "".join(
                p.get("text", "") for p in m.get("parts", []) if isinstance(p, dict)
            )
            if not content:
                continue
            out.append({
                "role": "assistant" if role in ("user", "simulated_user") else "user",
                "content": content,
            })
        if agent_utterance:
            out.append({"role": "user", "content": agent_utterance})
        return out

    # ---------------------------------------------------------------- stage A
    def _plan(self, persona: Persona, history: List[Dict[str, str]],
              agent_utterance: str, scenario: Scenario) -> Dict[str, Any]:
        goal = scenario.goal
        norm = self._inverted_history(history, None)  # user=agent, assistant=me
        transcript = "\n".join(
            f"{'AGENT' if m['role'] == 'user' else 'ME'}: {m['content']}"
            for m in norm
        ) or "(conversation not started)"
        sys = (
            "You track the private mental state of a researcher using a chat "
            "assistant to find datasets. Output STRICT JSON only, no prose."
        )
        user = f"""My research goal:
CONTEXT: {goal.context}
TARGET: {goal.topic}

My background: {_persona_brief(persona, scenario)}
My current frustration level (0-1): {self.frustration:.2f}
{_TASK_NOTE()}
{_prior_text(self.last_helpful) if _ACT_PRIOR_ON else ""}
Observed in the human training data for this task: about 41% of user turns are
questions, and roughly a quarter of agent answers are judged unhelpful. So
drill_down, add_constraint, clarify_agent and reject_with_reason are the common
moves; wrap_up and abandon are rare.

Before choosing abandon, check the transcript: have I ALREADY pushed back or
rephrased at least twice and still got nothing usable? One unhelpful answer is
not enough. Real users in this data reformulate, narrow the request, or ask the
assistant to search differently before giving up -- they rarely walk away on the
first miss. If I have not pushed back twice yet, choose reject_with_reason,
add_constraint or clarify_agent instead.

Before choosing wrap_up, check the transcript: have I actually interrogated the
suggestions -- asked about access or licensing, size, format, coverage, or the
details of a specific dataset -- or has the assistant merely listed candidates?
A first list of plausible datasets is not yet a result. Real users in this data
follow up on what they are offered before closing out. If I have not followed
up on the suggestions at least once, choose drill_down, check_access,
add_constraint or clarify_agent instead.

Conversation so far (AGENT = the assistant, ME = me):
{transcript}
LATEST AGENT MESSAGE: {agent_utterance or "(none - I speak first)"}

Return JSON:
{{
 "satisfied_criteria": [..], "missing_criteria": [..],
 "promising_items": [..],
 "agent_was_helpful": true|false,
 "frustration_delta": -0.1..0.3,
 "next_act": one of {ACTS},
 "act_argument": "what specifically to say/ask about, one line",
 "done": true|false,
 "outcome": "satisfied"|"abandoned"|null
}}"""
        raw = self._chat(
            [{"role": "system", "content": sys}, {"role": "user", "content": user}],
            temperature=self.t_plan, force_json=True,
        )
        try:
            state = json.loads(re.sub(r"```(json)?|```", "", raw).strip())
        except json.JSONDecodeError:
            logger.warning("Stage A returned non-JSON; defaulting plan")
            state = {"next_act": "drill_down", "act_argument": "most promising item",
                     "done": False, "outcome": None, "frustration_delta": 0.05}
        step = FRUSTRATION_STEP.get(
            (getattr(persona.individual_traits, "frustration_threshold", None) or "_default"),
            FRUSTRATION_STEP["_default"])
        delta = float(state.get("frustration_delta", 0.0) or 0.0)
        self.frustration = min(1.0, max(0.0, self.frustration + delta * (step / 0.18)))
        if self.frustration >= 0.95 and not state.get("done"):
            state.update({"next_act": "abandon", "done": True, "outcome": "abandoned"})
        self.last_state = state
        return state

    # ---------------------------------------------------------------- stage B
    def _realize(self, state: Dict[str, Any], persona: Persona,
                 history: List[Dict[str, str]], agent_utterance: str,
                 scenario: Scenario) -> str:
        style = getattr(persona.individual_traits, "interaction_style", None)
        act = state.get("next_act")
        n_words = self._target_len(style, act)
        _ex = _exemplars(act, style, len(history) // 2) if _EXEMPLARS_ON else []
        if not history:  # opening turns run longer in human data
            n_words = int(n_words * FIRST_TURN_BOOST)
        sys = f"""You are this person, typing in a chat with a dataset-search assistant:
{_persona_brief(persona, scenario)}

Rules:
- Write ONLY the next chat message, nothing else.
{_exemplar_block(_ex)}
- Perform this conversational move: {state.get("next_act")} -> {state.get("act_argument", "")}
- Length: aim for {n_words} words. Real users vary a lot -- some messages are a
  few words, others run several sentences. Do not write one uniform length.
- Do NOT open with "that X seems like the most promising option" or any fixed
  frame. Vary how you start: a bare question, a correction, a constraint you
  forgot, a complaint, a one-word reaction, or just naming the thing.
- No bullet points, no headers, no assistant politeness. You are the one being
  helped, not the helper: do not thank the assistant for a "helpful summary",
  do not praise its code, do not narrate how useful this was. Real users in
  this data push back bluntly when an answer misses ("i didn't list 3
  datasets", "you drifted away from my initial task"). Lowercase starts,
  missing punctuation, mild typos are all fine if natural.
- Never mention being simulated or an AI."""
        messages = [{"role": "system", "content": sys}]
        messages += self._inverted_history(history, agent_utterance)

        # PATCH3: Gemini rejects a request whose last message is a model turn
        # ("Requests ending with a model turn are not supported"). After role
        # inversion our own past turns carry the assistant role, so any history
        # ending on one of ours trips this. A trailing user-role nudge both
        # satisfies the API and restates the length target at the position the
        # model weights most heavily.
        lo, hi = max(4, int(n_words * 0.7)), int(n_words * 1.4)
        nudge = (f"Reply now as me, in about {n_words} words "
                 f"(anywhere from {lo} to {hi} is fine).")
        if not agent_utterance and not history:
            nudge = "(start the conversation) " + nudge
        if not messages[-1:] or messages[-1]["role"] != "user":
            messages.append({"role": "user", "content": nudge})
        else:
            messages[-1]["content"] = messages[-1]["content"] + "\n\n" + nudge

        text = self._clean(self._chat(messages, temperature=self.t_real))
        words = text.split()
        if len(words) > max(30, 2 * n_words):
            text = " ".join(words[: 2 * n_words])
        return text or self.rng.choice(FALLBACKS)

    # ----------------------------------------------------------------- public
    def generate_response(self, persona: Persona,
                          conversation_history: List[Dict[str, str]],
                          agent_utterance: str, scenario: Scenario) -> str:
        try:
            state = self._plan(persona, conversation_history, agent_utterance, scenario)
            return self._realize(state, persona, conversation_history,
                                 agent_utterance, scenario)
        except Exception:  # noqa: BLE001 - never leak errors into a run
            logger.exception("TwoStageStrategy failed; using fallback utterance")
            self.last_state = {"done": False, "outcome": None, "next_act": "fallback"}
            return self.rng.choice(FALLBACKS)

    @property
    def last_annotations(self) -> Optional[Dict[str, Any]]:
        """Dialogue-act annotation for the utterance just produced.

        Forwarded by the patched user_simulator into the API's `annotations`
        field, which the track uses for semantic-intent comparison.
        """
        act = self.last_state.get("next_act")
        if not act:
            return None
        return {
            "dialogue_act": act,
            "act_argument": self.last_state.get("act_argument", ""),
        }

    @property
    def wants_to_stop(self) -> bool:
        return bool(self.last_state.get("done"))

    def reset(self) -> None:
        """Call between conversations."""
        self.frustration = 0.0
        self.last_helpful = None
        self.last_state = {}
