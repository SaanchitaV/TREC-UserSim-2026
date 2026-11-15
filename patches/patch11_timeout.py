"""Patch 11: survive slow agents as well as failing ones.

Why
---
The official Task 2 run died on a 504 that arrived exactly 60s after the POST
(18:37:32 -> 18:38:32), i.e. the track's gateway gave up well inside our own
120s client timeout. The organisers then raised their gateway timeouts
(announced to participants on 2026-09-30) and advised adjusting any client-side
timeouts, because some agents can take longer to respond.

That inverts which side is the binding constraint. With their limit raised, a
slow agent can now exceed our 120s, and a client-side timeout raises
requests.exceptions.ReadTimeout -- which carries NO status code, so patch 10's
retry loop (which switches on 500/502/503/504) never sees it and the exception
propagates out of continue_conversation.

Changes
-------
1. TIMEOUT 120 -> 600s, overridable with USERSIM_HTTP_TIMEOUT, so it can be
   tuned without another patch if some agent turns out slower still.

2. RETRY ON EXCEPTIONS TOO. The loop now catches Timeout and ConnectionError
   alongside the 5xx status codes, so "the agent took too long" and "the gateway
   gave up on the agent" are handled identically -- wait and retry.

3. 6 -> 8 attempts. With backoff capped at 300s that is roughly 25 minutes of
   patience before aborting, which suits agents measured in minutes.

Failure is still loud: if every attempt fails the run raises rather than
reporting completion, and resumes on the same run_id.

Run after patch10:  python patch11_timeout.py
"""

from pathlib import Path

AC = Path("simulator/src/api_client.py")
src = AC.read_text()
changed = []

if "PATCH11" in src:
    print("patch11 already applied")
    raise SystemExit(0)

if "PATCH10" not in src:
    print("WARNING: patch10 not found in api_client.py -- run it first")
    raise SystemExit(1)

# ---- 0: os import for the env override --------------------------------------
if "\nimport os" not in src and not src.startswith("import os"):
    src = src.replace("import json", "import json\nimport os", 1)
    changed.append("os import")

# ---- 1: longer default client timeout ---------------------------------------
old_to = "        timeout: int = 120,"
new_to = ('        # PATCH11: the track\'s agents can take minutes; 120s was below\n'
          '        # their own (now raised) gateway limit and would fire first.\n'
          '        timeout: int = int(os.getenv("USERSIM_HTTP_TIMEOUT", "600")),')
if old_to in src:
    src = src.replace(old_to, new_to, 1)
    changed.append("timeout 120 -> 600s (USERSIM_HTTP_TIMEOUT)")

# ---- 2: retry on timeout exceptions as well as 5xx codes --------------------
old_loop = '''            import time as _time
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
            response = _resp'''

new_loop = '''            # PATCH11: a slow agent raises ReadTimeout (no status code), so the
            # 5xx-only loop from patch10 missed it entirely. Both mean the same
            # thing operationally -- the agent is not ready -- so both retry.
            import time as _time
            import requests as _rq
            _delay, _resp, _why = 20, None, ""
            for _attempt in range(8):
                try:
                    _resp = self.session.post(url, json=payload,
                                              timeout=self.timeout)
                    if _resp.status_code not in (500, 502, 503, 504):
                        break
                    _why = f"HTTP {_resp.status_code}"
                except (_rq.exceptions.Timeout,
                        _rq.exceptions.ConnectionError) as _e:
                    _resp, _why = None, f"{type(_e).__name__}"
                logger.warning(
                    "continue_run: %s (attempt %d/8) - agent not ready, "
                    "sleeping %ds before retry", _why, _attempt + 1, _delay)
                _time.sleep(_delay)
                _delay = min(_delay * 2, 300)
            else:
                raise RuntimeError(
                    f"continue_run: {_why} after 8 retries. Aborting rather "
                    f"than reporting a false completion -- resume with the "
                    f"same run_id ({run_id})."
                )
            response = _resp'''

if old_loop in src:
    src = src.replace(old_loop, new_loop, 1)
    changed.append("retry on Timeout/ConnectionError, 8 attempts")

AC.write_text(src)
print("patched:", ", ".join(changed) if changed else "nothing (already applied?)")
print("\nverify:")
print("  grep -c PATCH11 simulator/src/api_client.py      # expect 3")
print("  grep -n 'USERSIM_HTTP_TIMEOUT' simulator/src/api_client.py")
