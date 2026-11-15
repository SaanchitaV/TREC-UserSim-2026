"""Patch 10: treat 5xx as transient, not as run completion.

What went wrong
---------------
The official Task 2 run (sviyer_t2_exemplar) stopped at 16 of 57 conversations
and reported status='success', errors=[]. A single 504 at 18:38:32 did it:

    HTTP 504
    api_client: "Timeout on the agent side. Please try again in a few minutes."
    user_simulator: "Run completed (428 status received)"

Patch 8 stopped the 504 from crashing the run, but the response it returns is
byte-identical to the 428 return -- is_complete=True -- and user_simulator has
no way to tell them apart. So an agent-side timeout is read as "the run is
over", the loop exits, and the run is recorded as a success with 42 of 57
scenario-agent pairs never attempted.

The track guidelines are explicit that 5xx means wait and retry:

    "5xx errors: Indicate temporary communication issues with conversational
     agents or the infrastructure. We advise participants to review the
     detailed error message in the response, wait briefly, and retry."

Changes
-------
1. RETRY THE POST. continue_conversation now retries the same request on
   500/502/503/504 with exponential backoff (20s, 40s, 80s, 160s, 300s, 300s).
   The agent side needs minutes, not milliseconds, so the first sleep is long.

2. FAIL LOUDLY, NEVER SILENTLY. If every retry fails, raise instead of
   returning is_complete=True. A crash is recoverable -- the run resumes on the
   same run_id, per the guidelines -- whereas a false success burns the slot and
   is only discoverable by reading the turn count afterwards.

3. The 504 branch is kept as a backstop and now raises rather than reporting
   completion, so no future path can reintroduce the same confusion.

Run after patch9:  python patch10_transient_retry.py
"""

from pathlib import Path

AC = Path("simulator/src/api_client.py")
src = AC.read_text()
changed = []

if "PATCH10" in src:
    print("patch10 already applied")
    raise SystemExit(0)

# ---- 1: retry the POST on transient 5xx ------------------------------------
old_post = '''            response = self.session.post(url, json=payload, timeout=self.timeout)
            # PATCH8: a 504 gateway page is HTML, not JSON. Logging'''

new_post = '''            # PATCH10: a 5xx here is a transient agent/infrastructure timeout,
            # not the end of the run. Retry the same request with backoff; the
            # agent side recovers in minutes, so the waits are deliberately long.
            import time as _time
            _delay, _resp = 20, None
            for _attempt in range(6):
                _resp = self.session.post(url, json=payload, timeout=self.timeout)
                if _resp.status_code not in (500, 502, 503, 504):
                    break
                logger.warning(
                    "continue_run: HTTP %d (attempt %d/6) - transient error, "
                    "sleeping %ds before retry", _resp.status_code,
                    _attempt + 1, _delay)
                _time.sleep(_delay)
                _delay = min(_delay * 2, 300)
            else:
                raise RuntimeError(
                    f"continue_run: HTTP {_resp.status_code} after 6 retries. "
                    f"Aborting rather than reporting a false completion -- "
                    f"resume with the same run_id ({run_id})."
                )
            response = _resp

            # PATCH8: a 504 gateway page is HTML, not JSON. Logging'''

if old_post in src:
    src = src.replace(old_post, new_post)
    changed.append("5xx retry with backoff")

# ---- 2: the 504 backstop must never report completion -----------------------
old_504 = '''            # Handle 504 status code as timeout on the agent side
            if response.status_code == 504:
                logger.info(f"Timeout on the agent side. Please try again in a few minutes. (504 status): {run_id}")
                return APIResponse(
                    conversation_id="",
                    goal=Goal(id="", context="", target=""),
                    utterance=None,
                    is_complete=True,
                )'''

new_504 = '''            # PATCH10: this used to return is_complete=True, which is exactly
            # what the 428 branch below returns, so user_simulator ended the run
            # on an agent-side timeout and called it a success. Unreachable now
            # that the POST retries, but kept as a backstop that fails loudly.
            if response.status_code == 504:
                raise RuntimeError(
                    f"Agent-side timeout (504) survived retries for run {run_id}. "
                    f"Wait a few minutes and resume with the same run_id."
                )'''

if old_504 in src:
    src = src.replace(old_504, new_504)
    changed.append("504 no longer reports completion")

AC.write_text(src)
print("patched:", ", ".join(changed) if changed else "nothing (already applied?)")
print("\nverify:")
print("  grep -c PATCH10 simulator/src/api_client.py   # expect 3")
