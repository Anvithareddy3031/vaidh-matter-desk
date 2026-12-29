"""Connected demo. Usage: story.py [--workflow reactive|proactive|adaptive] [--approach single|sequential|parallel|adaptive] [--resume RUN_DIR]"""
import argparse, time
from pathlib import Path
from vaidh.llm import ROOT
from vaidh.story import Story

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--workflow", default="adaptive"); p.add_argument("--approach", default="adaptive"); p.add_argument("--resume"); p.add_argument("--trial", type=int, default=1); a = p.parse_args()
    root = Path(a.resume) if a.resume else ROOT / "runs" / "story" / f"{a.workflow}-{int(time.time())}"
    def show(s):
        if s.log and s.log[-1] is not show.last:
            show.last = x = s.log[-1]; r = x.get("result", {})
            print(f"\n[{x.get('clock', '')}] {x.get('request_id') or 'window ' + str(x.get('window'))} {x.get('actor', '')} -> {r.get('result_kind') or r.get('decision')} calls {r.get('usage', {}).get('model_calls')} tools {r.get('tool_calls')} {r.get('seconds')}s\n{(r.get('answer') or str([(q['action'], q['kind'], q['title'], q['owner'], q['due'], q['saved'].get('status')) for q in r.get('proposals', [])]))[:900]}", flush=True)
    show.last = None
    s = Story(root, a.workflow, a.approach, on_update=show, trial=a.trial)
    s.run(); print("\nEnded at event", s.cursor, "of", len(s.events), s.log[-1] if "stuck" in s.log[-1] else "", "\nRun folder", root)
