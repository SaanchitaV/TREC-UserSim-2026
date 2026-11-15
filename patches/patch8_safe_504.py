"""Patch 8 for the TREC UserSim baseline: survive agent-side 504s.

Task 2 debug run #2 completed 33 conversations cleanly (turns clustered 3-4,
0 strategy failures), then ended with status=error and
"Expecting value: line 1 column 1 (char 0)".

Cause: the organizers' agent took longer than 60 s and the gateway returned
504 with an HTML body. api_client.continue_run already has a 504 handler
("Timeout on the agent side. Please try again in a few minutes."), but the line
above it logs `response.json()` first -- and a 504 body is not JSON, so the
decode raises before the handler is ever reached.

Fix: log the body defensively, so non-JSON responses (504, and any other
gateway error page) fall through to the status-code handlers written for them.

Recovery after a 504 does not need code: re-run with the SAME --run-id. The
server answers 412 and the baseline's resume path calls get_session to restore
the interrupted conversation with its history.

Run after patch7:  python patch8_safe_504.py
"""

from pathlib import Path

API = Path("simulator/src/api_client.py")
src = API.read_text()

old = """            logger.info(f"Response of 'continue_run': {json.dumps(response.json())}")"""
new = """            # PATCH8: a 504 gateway page is HTML, not JSON. Logging
            # response.json() here raised before the 504 handler below could
            # run, so an agent-side timeout crashed the whole run.
            try:
                logger.info(f"Response of 'continue_run': {json.dumps(response.json())}")
            except ValueError:
                logger.info(
                    f"Response of 'continue_run': HTTP {response.status_code}, "
                    f"non-JSON body ({len(response.content)} bytes)"
                )"""

n = src.count(old)
if n and "PATCH8" not in src:
    API.write_text(src.replace(old, new))
    print(f"patched: safe body logging in continue_run ({n} site(s))")
else:
    print("nothing patched (already applied, or line not found)")
