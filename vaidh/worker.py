"""One agent worker process. It holds no state that matters: killing it at any point must be safe."""
import json, os, sys
from pathlib import Path
from .case_agent import CaseAgent
from .llm import LLM, ModelConfig
from .policy import Actor
from .store import Runtime, World


def main():
    root = Path(sys.argv[1])
    job = json.loads((root / "job.json").read_text())
    pipe = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)
    world, rt = World(root), Runtime(root)

    def emit(msg):
        pipe.write(json.dumps(msg) + "\n")
        for change in (reply := json.loads(sys.stdin.readline())).get("documents", []):
            agent.notify(change)
        return bool(reply.get("documents"))

    prior = sum(1 for t in rt.trace() if t["type"] == "model" and t["status"] != "cache_hit")
    llm = LLM(ModelConfig(**job["model"]), job["case"]["limits"]["max_model_calls"], log=rt.log, trial=job["trial"])
    llm.usage.model_calls = prior
    agent = CaseAgent(world, rt, Actor.from_common(job["case"]["initial_state"]["actor"]), job["case"], llm, job["mode"], emit, job["failures"], job.get("prompt_extra", ""), job.get("disable", []), job.get("rules"))
    cmd = json.loads(sys.stdin.readline())
    if "session" in cmd:
        agent.session(cmd["session"], cmd["n"])
        pipe.write(json.dumps({"done": True}) + "\n")
    else:
        pipe.write(json.dumps({"final": agent.run()}) + "\n")


if __name__ == "__main__":
    main()
