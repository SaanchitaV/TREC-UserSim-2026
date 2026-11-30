"""Patch 12: stop wrapping up on the agent's first list of candidates.

What the official Task 2 run showed
-----------------------------------
sviyer_t2_exemplar completed 57/57 conversations, 169 user turns, is_final on
57 of 57 (so every conversation ended on our own stopping decision, never on a
turn cap). Utterance length is the best we have achieved:

                     ours     humans
  mean words         30.4      31.5
  median             28        26
  sd                 20.6      26.8

But the conversation shape is wrong:

  turns/conversation   median 3   (humans: median 4, p90 6)
  question rate        0.31       (humans: 0.41)

  initial_query        36.1%      wrap_up   32.5%
  answer_agent         11.2%      drill_down 10.7%
  add_constraint        4.7%      reject_with_reason 3.6%
  abandon               1.2%      (corpus: drill_down ~23.7%, reject ~9.8%)

Openers plus closers are 69% of all turns. That is arithmetic, not taste: at
3 turns per conversation, turn 1 is an opener and turn 3 is a wrap-up, leaving
one turn for every other move. The act collapse and the turn-count shortfall
are one fault, and the question-rate shortfall is downstream of it -- wrap_up
and initial_query rarely end in a question, while drill_down carries 0.59.

Why it stops so early
---------------------
_TASK_NOTE's task-2 branch says "prefer wrapping up once 2-3 promising datasets
are identified". Every agent in this track answers the opening query with four
or five candidates, so that condition is met by the agent's FIRST reply and the
simulator may legitimately close on turn 2. The guard added earlier --

    "Choose wrap_up only when promising datasets have actually been identified
     in the transcript, not merely because the conversation has run several
     turns."

-- reinforces it rather than restraining it, because datasets HAVE been
identified. Note the asymmetry with abandon: abandon has a three-sentence
"have I pushed back at least twice?" guard and sits at 1.2%. wrap_up had no
equivalent and sits at 32.5%.

Changes
-------
1. _TASK_NOTE (task 2): reframe the first list of candidates as a starting
   point, and state that humans often run 5-6 turns, not just 4.

2. WRAP_UP GUARD: mirror the abandon guard's shape -- require that the
   suggestions have actually been interrogated (access, licensing, size,
   format, or detail on a specific item) before closing out.

Neither change touches length sampling, exemplar retrieval or Stage B, so the
utterance-level results above should carry over.

Risk: this may overshoot into 5-6 turns and push the act mix toward drill_down,
which is where the fully grounded run collapsed (drill_down 59%). Compare the
next run's act table against the corpus before preferring it to the submitted
run -- both can be submitted, so this is a comparison, not a replacement.

Run after patch11:  python patch12_stopping.py
"""

from pathlib import Path

TS = Path("simulator/src/two_stage_strategy.py")
src = TS.read_text()
changed = []

if "PATCH12" in src:
    print("patch12 already applied")
    raise SystemExit(0)

# ---- 1: reframe the task-2 stopping note ------------------------------------
old_note = '''        return ("Note: real users on this task finish in about 4 turns (rarely "
                "more than 6); prefer wrapping up once 2-3 promising datasets "
                "are identified.")'''

new_note = '''        # PATCH12: the old wording ("wrap up once 2-3 promising datasets are
        # identified") was satisfied by the agent's FIRST reply, since every
        # agent here opens with a list of candidates. Result: median 3 turns
        # and 32.5% wrap_up. Humans take 4 as a median, with p90 = 6.
        return ("Note: real users on this task typically take 4 user turns, and "
                "often 5 or 6. A list of candidate datasets in the assistant's "
                "FIRST reply is a starting point, not a result -- real users "
                "then check licensing, size, format or coverage, or ask for "
                "detail on specific items, before closing out.")'''

if old_note in src:
    src = src.replace(old_note, new_note, 1)
    changed.append("task-2 stopping note reframed")

# ---- 2: give wrap_up a guard matching the abandon guard ---------------------
old_guard = '''Choose wrap_up only when promising datasets have actually been identified in
the transcript, not merely because the conversation has run several turns.'''

new_guard = '''Before choosing wrap_up, check the transcript: have I actually interrogated the
suggestions -- asked about access or licensing, size, format, coverage, or the
details of a specific dataset -- or has the assistant merely listed candidates?
A first list of plausible datasets is not yet a result. Real users in this data
follow up on what they are offered before closing out. If I have not followed
up on the suggestions at least once, choose drill_down, check_access,
add_constraint or clarify_agent instead.'''

if old_guard in src:
    src = src.replace(old_guard, new_guard, 1)
    changed.append("wrap_up guard added")

TS.write_text(src)
print("patched:", ", ".join(changed) if changed else "nothing (already applied?)")
print("\nverify:")
print("  grep -c PATCH12 simulator/src/two_stage_strategy.py        # expect 1")
print("  grep -c 'Before choosing wrap_up' simulator/src/two_stage_strategy.py  # expect 1")
print("  python -c \"import ast,sys; ast.parse(open('simulator/src/two_stage_strategy.py').read())\" && echo SYNTAX OK")
