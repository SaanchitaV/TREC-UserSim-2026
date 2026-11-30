# TREC 2026 UserSim: a two-stage user simulator

Code for my submission to the [TREC 2026](https://trec.nist.gov/) User Simulation (UserSim) track, team `sviyer_ir`. The track asks participants to simulate the user side of conversational dataset search, in two tasks:

- **Task 1, next-utterance prediction.** Given a real conversation cut off at some point, produce the user's next utterance.
- **Task 2, end-to-end conversation generation.** Given a scenario and a live search agent, drive the whole conversation, including the decision to stop.

The system and its results are described in the notebook paper:

> Saanchita Vinodkumar Iyer. *Act One, and Scene: What a Stopping Rule Did to a Simulated User.* TREC 2026 notebook paper, User Simulation track. [PDF](paper/Act_One_and_Scene_TREC2026_UserSim_notebook.pdf)

## How the simulator works

The simulator separates what the user wants to do next from how they say it. Both stages call `gemini-3.6-flash` through LiteLLM.

- **Stage A, the planner,** keeps a hidden user state as JSON: which search criteria are satisfied, which are missing, a frustration level, the next dialogue act, and (for Task 2) whether the user is done. The act comes from a ten-act taxonomy for dataset search: `initial_query`, `add_constraint`, `drill_down`, `reject_with_reason`, `clarify_agent`, `answer_agent`, `check_access`, `express_frustration`, `wrap_up`, `abandon`.
- **Stage B, the realiser,** writes that act as an utterance in the persona's voice. Its target length is sampled from lognormal distributions fitted to the 266 human utterances in the track's training data.
- **Role inversion.** Agent messages are shown to the model as `user` turns and the simulated user's own past turns as `assistant` turns, so the model's natural turn position is the human's.
- **Optional corpus grounding,** each mechanism behind its own flag: retrieved human utterances as style exemplars for Stage B, the corpus act distribution shown to Stage A, and per-act length sampling.

The simulator is not a standalone program. It is a response strategy plugged into the organisers' baseline client, plus a set of patches to that client.

## Repository layout

| Path | What it is |
|---|---|
| `src/two_stage_strategy.py` | The two-stage strategy, in its final state (after patch 12) |
| `patches/` | The thirteen patch scripts, applied in order to the baseline client and the strategy. Each one's docstring records what the previous run showed and why the change was made. |
| `history/two_stage_strategy_v0.py` | The first version of the strategy, which the patch chain starts from |
| `scripts/setup_baseline.sh` | Clones the baseline at the right commit, applies the patches, installs the strategy |
| `scripts/label_human_acts.py` | Labels the human training utterances with the ten-act taxonomy (needed for grounding) |
| `notebooks/UserSim.ipynb` | The Colab notebook that drove development and the official runs, with outputs cleared |

## Setup

```bash
git clone https://github.com/SaanchitaV/TREC-UserSim-2026.git
cd TREC-UserSim-2026
scripts/setup_baseline.sh trec-usersim-baseline
cd trec-usersim-baseline
pip install litellm requests python-dotenv
```

The script checks out the baseline at commit `e04d2ae` (22 September 2026), which is the version this work was developed against. The patch scripts also apply cleanly to the baseline's later commit `916e3ac`.

Create `trec-usersim-baseline/.env` with the values you receive on registering for the track:

```
BASE_URL=<track API address>
TEAM_NAME="<your team name>"
AUTH_TOKEN=<your token>
LLM_MODEL=gemini/gemini-3.6-flash
```

and export a Gemini API key as `GEMINI_API_KEY`.

### Grounding data

The grounded runs need `human_acts.json`, which is derived from the track's training data and is not included here. With the training file from the organisers:

```bash
python ../scripts/label_human_acts.py --data final_dataset_curation_v1.json --out data/
export USERSIM_HUMAN_ACTS=$PWD/data/human_acts.json
```

## Running

```bash
USERSIM_STRATEGY=two_stage \
USERSIM_TASK=next_utterance_prediction \
USERSIM_MAX_TOKENS=1500 USERSIM_HTTP_TIMEOUT=600 \
python -m simulator.examples.complete_run \
    --task next_utterance_prediction \
    --run-id <run id> --description "<run description>"
```

For Task 2, use `end_to_end_conversation_generation` in both places. Add `-d` for a debug run.

| Variable | Effect |
|---|---|
| `USERSIM_STRATEGY=two_stage` | Use the two-stage strategy instead of the baseline's random one |
| `USERSIM_TASK` | Selects the task-specific stopping guidance in the planner prompt |
| `USERSIM_EXEMPLARS=1` | Stage B sees three retrieved human utterances of the chosen act |
| `USERSIM_ACT_PRIOR=1` | Stage A sees the corpus act distribution, conditioned on whether the last agent turn was helpful |
| `USERSIM_ACT_LEN=1` | Target length is sampled per act instead of per persona style |
| `USERSIM_GROUNDED=1` | Turns on all three grounding mechanisms |
| `USERSIM_HUMAN_ACTS` | Path to `human_acts.json` |
| `USERSIM_MAX_TOKENS` | Token budget per LLM call (default 4096) |
| `USERSIM_HTTP_TIMEOUT` | Client timeout in seconds for the track API (default 600) |

## The submitted runs

| Run | Task | Grounding flags | Planner prompt |
|---|---|---|---|
| `sviyer_t1_exemplar` | 1 | `USERSIM_EXEMPLARS=1` | before patch 12 |
| `sviyer_t1_frozen` | 1 | none | patch 12 |
| `sviyer_t1_actprior` | 1 | `USERSIM_ACT_PRIOR=1` | patch 12 |
| `sviyer_t2_exemplar` | 2 | `USERSIM_EXEMPLARS=1` | before patch 12 |
| `sviyer_t2_stopfix3` | 2 | `USERSIM_EXEMPLARS=1` | patch 12 |

All runs used `USERSIM_MAX_TOKENS=1500`.

Patch 12 revises the stopping rule: the agent's first list of candidates is treated as a starting point, and `wrap_up` requires that the suggestions have been followed up on at least once. To rebuild the code as it was before that patch:

```bash
SKIP_PATCH12=1 scripts/setup_baseline.sh trec-usersim-baseline-pre12
```

The `wrap_up` guard that patch 12 rewrites is part of the planner prompt in both tasks. `sviyer_t1_exemplar` was generated before patch 12 and the other two Task 1 runs after it, so the three Task 1 runs differ in that paragraph of the planner prompt as well as in grounding.

## Results

From the notebook paper, using the organisers' revised (majority-vote) dialogue-act annotation. JSD is the Jensen-Shannon divergence between a run's dialogue-act distribution and the human one (lower is better). Human-likeness is rated by annotators on a five-point scale.

**Task 1** (62 scenarios per run)

| Run | JSD | Human-likeness |
|---|---|---|
| Human reference | | 2.75 |
| `sviyer_t1_frozen` | 0.105 | 2.62 |
| `sviyer_t1_exemplar` | 0.109 | 2.88 |
| `sviyer_t1_actprior` | 0.122 | 2.81 |

**Task 2** (57 conversations per run)

| Run | JSD | User turns | Human-likeness |
|---|---|---|---|
| Human reference | | 3.6 | 2.91 |
| `sviyer_t2_exemplar` | 0.188 | 3.0 | 2.43 |
| `sviyer_t2_stopfix3` | 0.479 | 8.8 | 1.33 |

The act the planner chose was confirmed by the independent annotation on 85.5% to 88.7% of Task 1 turns and 96.4% of Task 2 turns for `sviyer_t2_exemplar`. The paper's main finding is that the stopping policy, and not the quality of the generated text, decided which dialogue acts appeared in Task 2.

## What is not in this repository

- **The baseline client.** It belongs to the track organisers and is fetched from [their repository](https://github.com/TREC-UserSim/trec-usersim-baseline) by the setup script.
- **Track data.** The training conversations, `human_acts.json` (which contains training utterances), run logs and the organisers' evaluation annotations are not redistributed here.
- **Credentials and the track API address.** Both come with track registration.

## Notes

- `src/two_stage_strategy.py` is kept exactly as it ran. It contains `_call_with_retry` twice, because one patch was applied twice during development. The two definitions are identical, so behaviour is unaffected.
- The default for `USERSIM_HUMAN_ACTS` is a Colab path. Set the variable explicitly.
- The notebook is a development log, not a clean pipeline. Its cells were not always run in the order they appear.

## Licence

MIT, see `LICENSE`. This covers the code in this repository, not the organisers' baseline or the track data.
