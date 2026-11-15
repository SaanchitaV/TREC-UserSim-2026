"""Patch 7 for the TREC UserSim baseline: keep going after is_final.

Task 2 debug run #1 produced one excellent conversation -- 4 user turns (the
human median), 0 failures, blunt pushback, abandon only after two rejections --
and then stopped. total_conversations was 1.

Cause: patch 6 set conversation_active = False when the simulated user sent
is_final=True, which exits the entire run loop. But the server's reply to an
is_final turn is the NEXT scenario (a fresh goal and conversation_id), not the
end of the run. The log shows that scenario arriving and being discarded. The
run is only over when the server returns 428 (response.is_complete).

Fix: after sending is_final, inspect the response the same way the loop already
does -- stop on 428, otherwise close this conversation, reset the strategy's
per-conversation state (frustration, last plan), and start the next one.

Run after patch6:  python patch7_continue_after_final.py
"""

from pathlib import Path

US = Path("simulator/src/user_simulator.py")
src = US.read_text()

old = """                    if _stop:
                        conversation_active = False
                        total_turns += 1
                        metrics["total_turns"] = total_turns
                        continue"""

new = """                    if _stop:
                        # PATCH7: is_final ends THIS conversation, not the run.
                        # The server answers with the next scenario; the run is
                        # only over on 428. Patch 6 exited here and dropped
                        # every remaining goal.
                        total_turns += 1
                        metrics["total_turns"] = total_turns
                        if response.is_complete:
                            logger.info("Run completed (428) after final turn")
                            conversation_active = False
                            continue
                        self.end_conversation()
                        conversation_count += 1
                        metrics["total_conversations"] = conversation_count
                        if hasattr(self.response_strategy, "reset"):
                            self.response_strategy.reset()
                        self.initiate_conversation(
                            run_id, response.conversation_id, response)
                        if response.utterance is not None:
                            self.state.add_agent_message(response.utterance)
                        logger.info(
                            "Started conversation %d after is_final",
                            conversation_count)
                        continue"""

if old in src and "PATCH7" not in src:
    US.write_text(src.replace(old, new))
    print("patched: continue to next scenario after is_final")
else:
    print("nothing patched (patch 6 missing, or patch 7 already applied?)")
