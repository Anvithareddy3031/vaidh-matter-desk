# VAIDH matter desk

An agentic assistant for a law firm, built for the Exploration Lab, IIT Kanpur assignment. One engine serves the story, the UI and the 12-case benchmark. All client people and matters are fictional.

## Set up
Python 3.11 on macOS or Linux. Tested on an Apple M1 with 8 GB of memory.

```sh
python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env      # add your own free-tier GEMINI_API_KEY and GROQ_API_KEY
```
Put the supplied data at `data/VAIDH_Agentic_AI_Data_230/`. The first library search downloads the query encoder BAAI/bge-m3 (about 2 GB).

## Run
| What | Command |
| --- | --- |
| UI, new story | `.venv/bin/python app.py`, then open http://localhost:8765 |
| UI, finished story to look around (no API key needed) | `.venv/bin/python app.py --resume demo_run` |
| Connected story, all 16 events | `.venv/bin/python story.py --workflow adaptive` |
| Continue a stopped story | `.venv/bin/python story.py --resume runs/story/<folder>` |
| Scroll story of one approval and one crash (← and → move one scene) | with the app running, open http://localhost:8765/story |
| Tests (no API calls) | `.venv/bin/python -m pytest -q tests` |
| Task 1 orchestration | `.venv/bin/python -m experiments.task1 --phase my_run` |
| Task 2 memory | `.venv/bin/python -m experiments.task2 --phase my_run` (add `--config thinking` for the second model configuration) |
| Task 2 lesson transfer | `.venv/bin/python -m experiments.lesson_transfer --phase my_run` |
| Task 3 investigation | `.venv/bin/python -m experiments.task3 --profiles plain metadata --phase my_run` |
| Task 4 workflows and recovery | `.venv/bin/python -m experiments.task4 --phase my_run` |
| Task 5 prompts | `.venv/bin/python -m experiments.task5_prompts optimise`, then `final` |
| Task 5 evaluators | `.venv/bin/python -m experiments.task5_eval run` |
| Ablation, reduced budget | `.venv/bin/python -m experiments.ablation_budget ablation` or `budget` |

Common benchmark: 12 cases and the three-trial C10/C12 repeats for both systems, 36 runs, with the supplied checker unchanged and the cache off:
```sh
./experiments/official.sh my_label      # writes results/my_label/
```
Or one part at a time, from `data/VAIDH_Agentic_AI_Data_230/common`:
```sh
../../../.venv/bin/python check.py --output out.json --agent ../../../.venv/bin/python ../../../agent.py
```

## Models and settings
Every experiment reads the model from `VAIDH_MODEL`. Set it explicitly: `export VAIDH_MODEL=gemini-3.1-flash-lite`. `export VAIDH_CACHE=off` forces new model calls. Temperature is 0. Calls are paced to 14 a minute, and the free tier stopped at roughly 460 to 540 calls per model per day in our runs. A run that hits the daily limit is saved but labelled `invalid_quota`, never counted.

| Used for | Model |
| --- | --- |
| Official 36 runs and first post-fix rerun, Task 1, Task 2, Task 4, ablation, reduced budget | gemini-3.1-flash-lite |
| Task 3, prompt optimiser and its stress cases, everything labelled second post-fix | gemini-3.5-flash-lite |
| Independent judge; separate second-model check (`experiments/groq_check.sh`, resumable) | openai/gpt-oss-120b on Groq |
| Query encoder | BAAI/bge-m3, float16 |

## Reset and resume
Every run gets a new folder under `runs/`, so a new run is a clean reset. **Reset workspace** in the UI does the same. `--resume` is different: it keeps committed effects, the event position and saved state. Deleting `runs/` removes all local state and the model cache.

## How to inspect a run
The `phase` column in `results/results.csv` says what a row is: `final` = main comparison; `dev*` = seen while building; `postfix` = rerun after a fix on a known case, not an unseen test; `invalid_*` = not evidence. `results/FREEZE.txt` holds the code hashes before the final runs, `results/FREEZE_2.txt` those before the post-fix runs, and `results/FREEZE_3.txt` those before the second post-fix runs. `results/SCORING_CORRECTIONS.md` lists every row changed by hand and why.

`world.db` is the simulated outside world: documents, approvals, calendar, tasks and receipts. `runtime.db` is the agent's own state: memory with sources, saved work, dependencies, proposals, checkpoints and a hash-chained trace. Per-run JSON with the trace is in `results/raw/`; every metric is one row in `results/results.csv`.

## Main results
| Test | Baseline | Proposed |
| --- | --- | --- |
| Official 36 runs, first attempt (`results/official`) | 14/18 | **17/18** |
| Same 36 after the first fixes (`results/official_postfix`) | 14/18 | 17/18 |
| Same 36 after the second fixes, on gemini-3.5-flash-lite (`results/official_postfix2`) | 15/18 | 18/18 |
| Reduced budget, 5 cases (3 model calls, 8 tool calls) | 1/5 | 5/5 |
| Second model, gpt-oss-120b (`results/groq_check`) | 4/12 | 8/12 |

- **Memory:** typed facts 14/14 and full history 14/14, with 67% less context for typed facts in the long case. An earlier development run gave typed facts 12/14.
- **Recovery:** 6/6 main runs recovered from a killed worker, with 0 duplicate effects.
- **Research:** one search rejected 3 of 6 supported claims; iterating rejected none. Exact evidence sentences were rarely found (at most 5/24).
- **Evaluators:** checking only the final outcome found 0 of 13 bad runs; state rules found 8 with no false alarm.

## Limitations
- C06 failed in the official run and C01 in the first rerun. Both causes are described in the report. Reruns are on known cases, not unseen tests.
- One unfamiliar Task 1 request still fails for all approaches, also after a fix. One needed action in the second Task 4 story is still missed.
- The stored lesson and the verifier showed no measured gain on the shared cases. No prompt version passed the two stress cases.
- Most comparisons have one trial per cell. The second story, stress cases and action labels were written during this project.
- The calendar and the receipt share one database. A real outside calendar would need its own idempotency key.
- The judgments are historical. This is not legal advice.

## AI assistance and reused work
This project was built with substantial help from an AI coding assistant (Claude Code), which wrote most of the code, the experiment scripts, this README, the draft documents, and the demo script and screen recording. Libraries: numpy, sentence-transformers, PyTorch, pytest. The UI follows the apple-design skill by Emil Kowalski. The scroll story follows the structure in the cinematic-scroll-websites skill by MotionSites (MIT).

**Own contribution:** I explored the working app and its finished demo story.
