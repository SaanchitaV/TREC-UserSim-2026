"""One-shot patcher for the TREC UserSim baseline.

Applies three fixes to the cloned repo:

1. PERSONA REFRESH (bug): `self.scenario` was set only at run start, so every
   turn used the FIRST scenario's persona even after the API served new
   scenarios. Debug run #1 showed 7 distinct personas served, 1 persona used.

2. DIALOGUE ACTS: `continue_conversation` hardcoded `annotations=None`, so the
   act chosen by the strategy never reached the API. Now it forwards
   `strategy.last_annotations` when the strategy exposes one.

3. STRATEGY: `complete_run.py` hardcodes RandomStrategy. Now it reads
   USERSIM_STRATEGY=two_stage to use TwoStageStrategy instead.

Run once after cloning:  python patch_simulator.py
"""

import re
from pathlib import Path

US = Path("simulator/src/user_simulator.py")
CR = Path("simulator/examples/complete_run.py")

src = US.read_text()
changed = []

# --- Fix 1: refresh self.scenario whenever a new scenario arrives -----------
# initiate_conversation receives the APIResponse (which carries .scenario);
# set self.scenario there so respond() always sees the CURRENT persona.
old_init = """        logger.info(f"Initiating conversation for run: {run_id}")

        # Initialize conversation state"""
new_init = """        logger.info(f"Initiating conversation for run: {run_id}")

        # PATCH: keep self.scenario in sync with the scenario just served, so
        # respond() conditions on the CURRENT persona rather than the first one.
        _sc = getattr(scenario, "scenario", scenario)
        if _sc is not None:
            self.scenario = _sc
            logger.info(f"Scenario refreshed. Persona: {_sc.persona}")

        # Initialize conversation state"""
if old_init in src:
    src = src.replace(old_init, new_init)
    changed.append("persona refresh")

# --- Fix 2: forward dialogue-act annotations to the API ---------------------
old_ann = """                sources=None,
                annotations=None,"""
new_ann = """                sources=None,
                annotations=getattr(self.response_strategy, "last_annotations", None),"""
if old_ann in src:
    src = src.replace(old_ann, new_ann)
    changed.append("dialogue-act annotations")

US.write_text(src)

# --- Fix 3: make the strategy selectable via env var -----------------------
cr = CR.read_text()
if "USERSIM_STRATEGY" not in cr:
    cr = cr.replace(
        "from simulator.src.response_strategies import",
        "import os\nfrom simulator.src.two_stage_strategy import TwoStageStrategy\n"
        "from simulator.src.response_strategies import",
        1,
    )
    cr = re.sub(
        r"(\w+)\s*=\s*RandomStrategy\(\)",
        lambda m: (
            f"{m.group(1)} = (TwoStageStrategy(model=os.getenv('LLM_MODEL', 'gemini/gemini-3.6-flash'))\n"
            f"                    if os.getenv('USERSIM_STRATEGY') == 'two_stage' else RandomStrategy())"
        ),
        cr,
        count=1,
    )
    CR.write_text(cr)
    changed.append("strategy selector")

print("patched:", ", ".join(changed) if changed else "nothing (already applied?)")
