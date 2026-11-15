"""Patch 4 for the TREC UserSim two-stage strategy.

Debug run #4 was clean on plumbing -- 64/64 persona refreshes, 0 strategy
failures, 0 API errors, 64/64 unique utterances -- but every utterance was
truncated mid-word (mean 11.2 words, max 19, question rate 0.02 because the
trailing "?" was being cut off).

Cause: `_chat` sends max_tokens=500. On Gemini 3 models that budget is shared
with the model's internal reasoning tokens, which Stage B consumes before it
emits any visible text. The reply is then cut off wherever the budget runs out
-- hence endings like "kaggle-" and "could you tell".

Fix: raise the cap well above anything a chat utterance needs, and let the
existing word-count truncation in _realize (2 * n_words) do the actual length
control. Also allow an env override so the official runs can be tuned without
another code edit.

Run after patch3:  python patch4_token_budget.py
"""

from pathlib import Path

TS = Path("simulator/src/two_stage_strategy.py")
src = TS.read_text()
changed = []

old = """            model=self.model, messages=messages, temperature=temperature,
            max_tokens=500,
        )"""

new = """            model=self.model, messages=messages, temperature=temperature,
            # PATCH4: Gemini 3 spends this budget on internal reasoning tokens
            # before emitting visible text, so 500 truncated every Stage B
            # utterance mid-word (run #4: max 19 words, "?" cut off). Length is
            # controlled by the word-count cap in _realize, not by this.
            max_tokens=int(os.getenv("USERSIM_MAX_TOKENS", "4096")),
        )"""

if old in src:
    src = src.replace(old, new)
    changed.append("max_tokens 500 -> 4096 (env-overridable)")

if "\nimport os" not in src and "import os\n" not in src.split("class ")[0]:
    # add the import next to the other stdlib imports
    src = src.replace("import json", "import json\nimport os", 1)
    changed.append("import os")

TS.write_text(src)
print("patched:", ", ".join(changed) if changed else "nothing (already applied?)")
