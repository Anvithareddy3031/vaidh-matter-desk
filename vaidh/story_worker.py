"""Agent worker for the story. Holds nothing that matters; SIGKILL at any point must be safe."""
import json, os, sys
from pathlib import Path
from .corpus import Corpus
from .llm import ModelConfig
from .matter import MatterAgent
from .policy import Actor
from .store import Runtime, World


def main():
    root, cfg = Path(sys.argv[1]), json.loads(sys.argv[2])
    pipe = os.fdopen(os.dup(1), "w", buffering=1); os.dup2(2, 1)
    say = lambda m: pipe.write(json.dumps(m, ensure_ascii=False) + "\n")
    w, rt, corpus = World(root), Runtime(root), Corpus()

    def emit(m):
        say(m)
        return json.loads(sys.stdin.readline())
    for line in sys.stdin:
        m = json.loads(line)
        a = MatterAgent(w, rt, Actor.from_story(m["actor"]), m["clock"], corpus, ModelConfig(**cfg["model"]), cfg["approach"], cfg["workflow"], cfg["max_calls"], cfg["max_tools"], emit, cfg.get("prompt_extra", ""), cfg.get("lessons", True), cfg.get("trial", 1), cfg.get("disable", ()))
        out = a.window() if m["type"] == "window" else a.handle(m["request"])
        say({"done": out, "usage": a.llm.usage.public(), "tool_calls": a.box.used})


if __name__ == "__main__":
    main()
