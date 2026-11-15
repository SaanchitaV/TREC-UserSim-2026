"""Label the 266 human user utterances in the TREC UserSim training data with
the simulator's 10-act taxonomy, and cache the result.

Why this exists
---------------
The training corpus (final_dataset_curation_v1.json, 64 conversations, 266 user
utterances) carries no dialogue-act labels. Our Stage A uses a 10-act taxonomy,
so before we can retrieve real human utterances as style exemplars *matched by
act*, the human side needs labelling once.

Two outputs, both reusable:

  human_acts.json        one record per human utterance: text, act, persona,
                         turn index, preceding agent turn and its helpful flag.
                         This is the retrieval pool for exemplar grounding.

  human_act_distribution.json
                         the observed act distribution over real users. We have
                         never had this -- only our simulator's act mix -- so it
                         is both a calibration target and a reportable number.

Cost: one LLM call per utterance (266), batched 8 at a time to keep prompts
small, with the same retry/backoff behaviour as the simulator.

Usage (Colab):
    python label_human_acts.py \
        --data /content/drive/MyDrive/usersim/final_dataset_curation_v1.json \
        --out  /content/drive/MyDrive/usersim/
"""

import argparse
import json
import os
import re
import time
from collections import Counter
from pathlib import Path

from litellm import completion

ACTS = [
    "initial_query", "add_constraint", "drill_down", "reject_with_reason",
    "clarify_agent", "answer_agent", "check_access", "express_frustration",
    "wrap_up", "abandon",
]

ACT_GUIDE = """\
initial_query       - first statement of the information need
add_constraint      - adds a new requirement or narrows the need
drill_down          - asks for more detail about something already offered
reject_with_reason  - says a suggestion does not fit, and why
clarify_agent       - asks the assistant what it meant / what it can do
answer_agent        - answers a question the assistant asked
check_access        - asks how to obtain, download or license something
express_frustration - signals annoyance at lack of progress
wrap_up             - closes out having got something usable
abandon             - gives up without the need being met"""

SYS = (
    "You label utterances from real users searching for research datasets with "
    "a dialogue act. Output STRICT JSON only: a list of objects "
    '{"i": <index>, "act": "<one act>"}. Use exactly one act per utterance, '
    "chosen from the given list."
)


def call(messages, model, attempts=4):
    for i in range(attempts):
        try:
            return completion(
                model=model, messages=messages, temperature=0.0,
                max_tokens=int(os.getenv("USERSIM_MAX_TOKENS", "4096")),
                response_format={"type": "json_object"},
            )
        except Exception as e:
            msg = str(e)
            if not any(s in msg for s in ("429", "503", "RateLimit",
                                          "Overloaded", "UNAVAILABLE")):
                raise
            m = re.search(r'"?retryDelay"?:?\s*"?(\d+(?:\.\d+)?)s', msg)
            wait = float(m.group(1)) + 1 if m else min(2 ** i * 5, 60)
            print(f"  transient error, sleeping {wait:.0f}s")
            time.sleep(wait)
    raise RuntimeError("LLM call failed after retries")


def load_utterances(path):
    """Flatten the corpus into one record per human utterance, with the
    preceding agent turn and that turn's human helpfulness rating."""
    out = []
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            msgs = rec["chat_messages"]
            persona = rec["scenario"].get("persona", {})
            goal = rec["scenario"].get("goal", {})
            user_idx = 0
            prev_agent, prev_helpful = None, None
            for m in msgs:
                if m["participant_name"] == "User":
                    out.append({
                        "record_id": rec["record_id"],
                        "conversation_id": rec["conversation_id"],
                        "turn_index": user_idx,
                        "text": m["text"],
                        "n_words": len(m["text"].split()),
                        "is_question": "?" in m["text"],
                        "persona": persona,
                        "goal_discipline": goal.get("discipline"),
                        "prev_agent_text": (prev_agent or "")[:1500],
                        "prev_agent_helpful": prev_helpful,
                    })
                    user_idx += 1
                else:
                    prev_agent = m.get("text", "")
                    prev_helpful = m.get("annotations", {}).get("helpful")
    return out


def label(records, model, batch=8):
    """Label in small batches; each utterance is shown with its position and
    the assistant turn it responds to, since act depends on both."""
    for start in range(0, len(records), batch):
        chunk = records[start:start + batch]
        lines = []
        for i, r in enumerate(chunk):
            prev = r["prev_agent_text"][:400].replace("\n", " ")
            lines.append(
                f'[{i}] (user turn {r["turn_index"] + 1} of this conversation)\n'
                f'    assistant said before: {prev or "(nothing -- conversation start)"}\n'
                f'    user wrote: {r["text"][:600]}'
            )
        user_msg = (
            f"Acts:\n{ACT_GUIDE}\n\n"
            f"Label each utterance below.\n\n" + "\n\n".join(lines)
        )
        resp = call([{"role": "system", "content": SYS},
                     {"role": "user", "content": user_msg}], model)
        raw = resp.choices[0].message.content
        try:
            parsed = json.loads(raw)
            items = parsed if isinstance(parsed, list) else next(
                v for v in parsed.values() if isinstance(v, list))
        except Exception:
            print(f"  batch at {start}: unparseable, marking unlabelled")
            items = []
        got = {int(it["i"]): it["act"] for it in items
               if str(it.get("act")) in ACTS}
        for i, r in enumerate(chunk):
            r["act"] = got.get(i, "unlabelled")
        print(f"  labelled {start + len(chunk)}/{len(records)}")
    return records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=os.getenv("USERSIM_MODEL",
                                                 "gemini/gemini-3.6-flash"))
    args = ap.parse_args()

    recs = load_utterances(args.data)
    print(f"loaded {len(recs)} human utterances "
          f"from {len({r['conversation_id'] for r in recs})} conversations")

    recs = label(recs, args.model)

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "human_acts.json").write_text(json.dumps(recs, indent=1))

    dist = Counter(r["act"] for r in recs)
    total = sum(dist.values())
    summary = {
        "n_utterances": total,
        "counts": dict(dist.most_common()),
        "proportions": {k: round(v / total, 4) for k, v in dist.most_common()},
    }
    (outdir / "human_act_distribution.json").write_text(json.dumps(summary, indent=1))

    print("\nhuman act distribution:")
    for k, v in dist.most_common():
        print(f"  {k:<20} {v:>4}  {v / total:6.1%}")
    print(f"\nwrote {outdir/'human_acts.json'} and "
          f"{outdir/'human_act_distribution.json'}")


if __name__ == "__main__":
    main()
