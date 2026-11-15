"""Patch 6 for the TREC UserSim baseline: Task 2 stopping + abandon guard.

Debug run #8 froze Task 1: mean 29.0 words (human 31.5), median 23.5 (26),
sd 18.3 (26.8), question rate 0.41 (0.41 exactly), 64/64 unique, 0 failures.

Two things left before Task 2 can run:

1. TASK 2 NEVER STOPS. The conversation loop in user_simulator.run_complete
   passes is_final=False on every single turn and never asks the strategy
   whether the user is done. Stage A's `done` flag -- the entire reason for the
   two-stage design -- is dead code in Task 2, so the simulator would keep
   talking until max_turns while the human median is about 4 user turns. The
   loop now checks strategy.wants_to_stop after each utterance, sends
   is_final=True on that turn, and closes the conversation.

2. OVER-ABANDONING. Run #8's act mix was 37% abandon (38 of 102), with
   utterances like "abandoning search, no lerner literature". Stage A was
   declaring the goal unreachable on the first unhelpful answer; the humans in
   the training data pushed back, rephrased, and asked the agent to search
   differently before giving up. `done` came back true on 434 of 486 reads.
   The prompt now requires evidence of repeated failure before abandon.

Run after patch5:  python patch6_task2_stopping.py
"""

from pathlib import Path

US = Path("simulator/src/user_simulator.py")
TS = Path("simulator/src/two_stage_strategy.py")
changed = []

# ---- 1: honour the strategy's stopping decision in the Task 2 loop ----------
src = US.read_text()
old = """                    user_response = self.respond()
                    logger.debug(f"Generated response: {user_response[:100]} ...")

                    # Continue the conversation
                    response = self.continue_conversation(
                        response_text=user_response,
                        is_final=False,
                        task_name=task_name,
                        debug=debug,
                    )"""

new = """                    user_response = self.respond()
                    logger.debug(f"Generated response: {user_response[:100]} ...")

                    # PATCH6: the loop used to hardcode is_final=False, so the
                    # simulator could never end a conversation itself and ran to
                    # max_turns every time (human median is ~4 user turns). Ask
                    # the strategy whether this utterance is the last one.
                    _stop = bool(getattr(self.response_strategy,
                                         "wants_to_stop", False))
                    if _stop:
                        logger.info(
                            "Simulated user is done (%s); sending is_final=True",
                            getattr(self.response_strategy, "last_state", {})
                            .get("outcome") or "no outcome",
                        )

                    # Continue the conversation
                    response = self.continue_conversation(
                        response_text=user_response,
                        is_final=_stop,
                        task_name=task_name,
                        debug=debug,
                    )

                    if _stop:
                        conversation_active = False
                        total_turns += 1
                        metrics["total_turns"] = total_turns
                        continue"""

if old in src and "PATCH6" not in src:
    US.write_text(src.replace(old, new))
    changed.append("Task 2 stopping wired to strategy")

# ---- 2: make abandon require repeated failure ------------------------------
ts = TS.read_text()
old_rule = """wrap_up and abandon are rare and only fire when the goal is genuinely
met or genuinely dead."""
new_rule = """wrap_up and abandon are rare.

Before choosing abandon, check the transcript: have I ALREADY pushed back or
rephrased at least twice and still got nothing usable? One unhelpful answer is
not enough. Real users in this data reformulate, narrow the request, or ask the
assistant to search differently before giving up -- they rarely walk away on the
first miss. If I have not pushed back twice yet, choose reject_with_reason,
add_constraint or clarify_agent instead.

Choose wrap_up only when promising datasets have actually been identified in
the transcript, not merely because the conversation has run several turns."""
if old_rule in ts:
    TS.write_text(ts.replace(old_rule, new_rule))
    changed.append("abandon guard")

print("patched:", ", ".join(changed) if changed else "nothing (already applied?)")
