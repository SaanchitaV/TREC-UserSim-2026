"""Patch 2 for the TREC UserSim baseline.

Fixes two things debug run #2 exposed:

1. PERSONA REFRESH (real fix). Patch 1 put the refresh in
   `initiate_conversation`, but in Task 1 that is only called on the
   new-conversation branch. Every ordinary turn returns a fresh scenario on
   the normal `continue` path, which skipped it -- so all 64 turns still used
   the first persona. The refresh now happens in `continue_conversation`,
   right after the API returns, which covers every turn.

2. RETRY / BACKOFF. Run #2 logged 90 rate-limit errors and 38 overload
   errors; all 64 turns fell back. `_chat` now retries with exponential
   backoff and honours the server's own retryDelay when it gives one.

Run after patch_simulator.py:  python patch2_persona_and_retry.py
"""

from pathlib import Path

US = Path("simulator/src/user_simulator.py")
TS = Path("simulator/src/two_stage_strategy.py")
changed = []

# ---- Fix 1: refresh persona on EVERY continue, not just new conversations ----
src = US.read_text()
old = """            # Update state
            self.state.turn_count += 1"""
new = """            # PATCH2: Task 1 serves a fresh scenario on every continue, and the
            # new-conversation branch is not taken, so refresh here -- otherwise
            # respond() keeps conditioning on the FIRST persona for the whole run.
            _sc = getattr(response, "scenario", None)
            if _sc is not None:
                self.scenario = _sc
                logger.info(f"Scenario refreshed. Persona: {_sc.persona}")

            # Update state
            self.state.turn_count += 1"""
if old in src and "PATCH2" not in src:
    US.write_text(src.replace(old, new))
    changed.append("persona refresh (continue path)")

# ---- Fix 2: retry with backoff inside the strategy's _chat ----
ts = TS.read_text()
if "_chat_with_retry" not in ts:
    ts = ts.replace(
        "        resp = completion(**kwargs)",
        """        resp = self._call_with_retry(kwargs)""",
    )
    helper = '''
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
                m = _re.search(r'"?retryDelay"?:?\\s*"?(\\d+(?:\\.\\d+)?)s', msg)
                wait = float(m.group(1)) + 1 if m else min(2 ** i * 5, 60)
                logger.warning(
                    f"LLM transient error (attempt {i+1}/{attempts}); "
                    f"sleeping {wait:.0f}s"
                )
                time.sleep(wait)
        raise last

'''
    # insert the helper just before _chat's definition
    ts = ts.replace("    def _chat(", helper + "    def _chat(", 1)
    TS.write_text(ts)
    changed.append("retry/backoff in strategy")

print("patched:", ", ".join(changed) if changed else "nothing (already applied?)")
