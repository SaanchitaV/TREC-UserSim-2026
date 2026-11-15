"""Patch 3 for the TREC UserSim two-stage strategy.

Fixes what debug run #3 exposed. Run #3 result: 64/64 persona refreshes,
0 rate-limit errors, but 20/64 turns failed and the surviving utterances were
too short and too formulaic (mean 12.5 words vs 31.5 in the human data,
sd 3.6 vs 26.8, and most openings were "that X seems like the most promising").

1. TRAILING-ASSISTANT 400. Role inversion makes the simulated user the
   "assistant" role, so when a scenario's history ends on one of our own turns
   the request ends with a model turn and Gemini rejects it:
       400 "Requests ending with a model turn are not supported."
   That was every one of the 20 failures. Fix: if the inverted message list
   ends on assistant, append a short user-role nudge before sending.

2. LENGTH CONDITIONING. The sampled target from LENGTH_PRIORS was stated once,
   mid-prompt, as "About N words" and the model ignored it. Now it is given as
   an explicit range, repeated in the final user-role nudge (most recent
   instruction wins), and a floor is enforced so short-target draws are not
   also truncated from above.

3. OPENER VARIETY. The act argument alone produced one template. The prompt now
   forbids the observed stock opening and asks for the move to be performed
   without a fixed frame.

4. META-NARRATION. One run-#3 utterance leaked reasoning about the conversation
   ("...as the model response to something prior, but then the user turn is").
   _clean now drops lines that talk about the conversation instead of being a
   turn in it.

Run after patch2:  python patch3_stageb.py
"""

from pathlib import Path

TS = Path("simulator/src/two_stage_strategy.py")
src = TS.read_text()
changed = []

# ---- 1 + 2 + 3: rewrite the tail of _realize --------------------------------
old = '''        messages = [{"role": "system", "content": sys}]
        messages += self._inverted_history(history, agent_utterance)
        if not agent_utterance and not history:
            messages.append({"role": "user", "content": "(start the conversation)"})
        text = self._clean(self._chat(messages, temperature=self.t_real))
        words = text.split()
        if len(words) > max(30, 3 * n_words):
            text = " ".join(words[: 3 * n_words])
        return text or self.rng.choice(FALLBACKS)'''

new = '''        messages = [{"role": "system", "content": sys}]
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
            messages[-1]["content"] = messages[-1]["content"] + "\\n\\n" + nudge

        text = self._clean(self._chat(messages, temperature=self.t_real))
        words = text.split()
        if len(words) > max(30, 2 * n_words):
            text = " ".join(words[: 2 * n_words])
        return text or self.rng.choice(FALLBACKS)'''

if old in src:
    src = src.replace(old, new)
    changed.append("trailing-user nudge + length restated")

# stronger length line and an anti-template rule in the system prompt
old_rules = '''- About {n_words} words. Real users type short, sometimes vague messages.'''
new_rules = '''- Length: aim for {n_words} words. Real users vary a lot -- some messages are a
  few words, others run several sentences. Do not write one uniform length.
- Do NOT open with "that X seems like the most promising option" or any fixed
  frame. Vary how you start: a bare question, a correction, a constraint you
  forgot, a complaint, a one-word reaction, or just naming the thing.'''
if old_rules in src:
    src = src.replace(old_rules, new_rules)
    changed.append("length + anti-template rules")

# ---- 4: drop meta-narration in _clean ---------------------------------------
old_clean = '''        text = re.sub(r"\\n{2,}", "\\n", text)
        return text'''
new_clean = '''        text = re.sub(r"\\n{2,}", "\\n", text)
        # PATCH3: drop lines that discuss the conversation rather than being a
        # turn in it (run #3 leaked "...as the model response to something
        # prior, but then the user turn is").
        meta = re.compile(
            r"(model response|the user turn|as the assistant|previous turn|"
            r"in this conversation|the prompt|I should|let me write)",
            re.I)
        kept = [ln for ln in text.split("\\n") if ln.strip() and not meta.search(ln)]
        text = "\\n".join(kept).strip() if kept else ""
        return text'''
if old_clean in src:
    src = src.replace(old_clean, new_clean)
    changed.append("meta-narration filter")

TS.write_text(src)
print("patched:", ", ".join(changed) if changed else "nothing (already applied?)")
