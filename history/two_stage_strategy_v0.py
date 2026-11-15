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
import logging
import math
import random
import re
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
        self.last_state: Dict[str, Any] = {}

    # ------------------------------------------------------------------ utils
    def _chat(self, messages: List[Dict[str, str]], temperature: float,
              force_json: bool = False) -> str:
        kwargs: Dict[str, Any] = dict(
            model=self.model, messages=messages, temperature=temperature,
            max_tokens=500,
        )
        if self.api_base:
            kwargs["api_base"] = self.api_base
        if force_json:
            kwargs["response_format"] = {"type": "json_object"}
        resp = completion(**kwargs)
        return resp.choices[0].message.content or ""

    @staticmethod
    def _clean(text: str) -> str:
        """Strip model-speak: think tags, markdown structure, wrapping quotes."""
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
        text = re.sub(r"^#+\s.*$", "", text, flags=re.M)           # headers
        text = re.sub(r"^\s*[-*\u2022]\s+", "", text, flags=re.M)  # bullets
        text = text.strip().strip('"\u201c\u201d').strip()
        text = re.sub(r"\n{2,}", "\n", text)
        return text

    def _target_len(self, style: Optional[str]) -> int:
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
Note: real users on this task finish in about 4 turns (rarely more than 6);
prefer wrapping up once 2-3 promising datasets are identified.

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
        n_words = self._target_len(style)
        if not history:  # opening turns run longer in human data
            n_words = int(n_words * FIRST_TURN_BOOST)
        sys = f"""You are this person, typing in a chat with a dataset-search assistant:
{_persona_brief(persona, scenario)}

Rules:
- Write ONLY the next chat message, nothing else.
- Perform this conversational move: {state.get("next_act")} -> {state.get("act_argument", "")}
- About {n_words} words. Real users type short, sometimes vague messages.
- No bullet points, no headers, no assistant politeness. Lowercase starts,
  missing punctuation, mild typos are all fine if natural.
- Never mention being simulated or an AI."""
        messages = [{"role": "system", "content": sys}]
        messages += self._inverted_history(history, agent_utterance)
        if not agent_utterance and not history:
            messages.append({"role": "user", "content": "(start the conversation)"})
        text = self._clean(self._chat(messages, temperature=self.t_real))
        words = text.split()
        if len(words) > max(30, 3 * n_words):
            text = " ".join(words[: 3 * n_words])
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
        self.last_state = {}
