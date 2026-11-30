"""Patch 5 for the TREC UserSim two-stage strategy.

Debug run #5 calibrated length well (mean 34.0 / median 27.5 / sd 26.3 against
human 31.5 / 26 / 26.8) with 0 failures and 64/64 unique utterances. The one
remaining mismatch was the question rate: 0.05 against 0.41 in the human data.

Cause, visible in the run-#5 samples ("i'm all set", "i'll call off the search
here", "thank you, these provide useful data"): Stage A was choosing wrap_up
and abandon on most turns. Its prompt carried

    "real users on this task finish in about 4 turns (rarely more than 6);
     prefer wrapping up once 2-3 promising datasets are identified"

which is correct for Task 2, where the simulator drives a whole conversation
and has to decide when to stop. Task 1 is different: it hands the simulator a
mid-conversation history truncated at turn k and asks for the single next
utterance. Those histories are usually already several turns deep, so Stage A
read them as "this has run long" and closed out -- where the real human at that
point almost always asked something instead.

Changes:

1. TASK-AWARE STOPPING. The wrap-up nudge now only appears for Task 2. Task 1
   gets the opposite framing: this is mid-conversation, predict what the person
   said next, and wrap up only if the history itself shows the goal is met.
   The task is read from USERSIM_TASK (set by complete_run's --task), defaulting
   to next_utterance_prediction.

2. ACT PRIOR FROM THE TRAINING DATA. Stage A now sees the observed act mix --
   41% of human user turns are questions, agent responses are rated unhelpful
   24% of the time -- so drill_down / add_constraint / clarify_agent dominate
   and wrap_up / abandon stay rare.

3. NO ASSISTANT POLITENESS. Run #5 produced "thanks for the helpful summary and
   the starter code, this gives me a really good starting point!" -- which reads
   as an assistant, not a researcher. The training data has users pushing back
   bluntly ("i didn't list 3 datasets", "you drifted away from my initial
   task"). Stage B is now told so explicitly.

Run after patch4:  python patch5_acts_and_stopping.py
"""

from pathlib import Path

TS = Path("simulator/src/two_stage_strategy.py")
src = TS.read_text()
changed = []

# ---- 1 + 2: task-aware stopping and act prior in the Stage A prompt ---------
old = '''My current frustration level (0-1): {self.frustration:.2f}
Note: real users on this task finish in about 4 turns (rarely more than 6);
prefer wrapping up once 2-3 promising datasets are identified.
'''
new = '''My current frustration level (0-1): {self.frustration:.2f}
{_TASK_NOTE()}
Observed in the human training data for this task: about 41% of user turns are
questions, and roughly a quarter of agent answers are judged unhelpful. So
drill_down, add_constraint, clarify_agent and reject_with_reason are the common
moves; wrap_up and abandon are rare and only fire when the goal is genuinely
met or genuinely dead.
'''
if old in src:
    src = src.replace(old, new)
    changed.append("task-aware stopping + act prior")

# the helper the prompt calls
helper = '''

def _TASK_NOTE() -> str:
    """Stopping guidance differs by task.

    Task 2 drives a whole conversation and must decide when to stop; the human
    median is about 4 user turns. Task 1 predicts one utterance from a history
    truncated mid-conversation, so 'this has gone on a while' is not a reason to
    close out -- the human usually asked something else next.
    """
    task = os.getenv("USERSIM_TASK", "next_utterance_prediction")
    if task == "end_to_end_conversation_generation":
        return ("Note: real users on this task finish in about 4 turns (rarely "
                "more than 6); prefer wrapping up once 2-3 promising datasets "
                "are identified.")
    return ("Note: this is the MIDDLE of a conversation. Predict what this "
            "person typed next. Length of the history so far is NOT a reason "
            "to wrap up -- only wrap up if the history itself shows the goal "
            "is already met or clearly unreachable.")

'''
if "_TASK_NOTE" in src and "def _TASK_NOTE" not in src:
    anchor = "class TwoStageStrategy"
    src = src.replace(anchor, helper.lstrip("\n") + "\n" + anchor, 1)
    changed.append("_TASK_NOTE helper")

# ---- 3: no assistant politeness in Stage B ----------------------------------
old_rule = '''- No bullet points, no headers, no assistant politeness.'''
new_rule = '''- No bullet points, no headers, no assistant politeness. You are the one being
  helped, not the helper: do not thank the assistant for a "helpful summary",
  do not praise its code, do not narrate how useful this was. Real users in
  this data push back bluntly when an answer misses ("i didn't list 3
  datasets", "you drifted away from my initial task").'''
if old_rule in src:
    src = src.replace(old_rule, new_rule)
    changed.append("anti-politeness rule")

TS.write_text(src)
print("patched:", ", ".join(changed) if changed else "nothing (already applied?)")
