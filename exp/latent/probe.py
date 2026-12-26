"""Real TextWorld transitions, no Ray or model needed."""

import json
import os
from importlib.metadata import version
from pathlib import Path

import textworld
from alfworld.agents.utils.misc import Demangler

from .facts import labels, snapshot


def games(pattern):
    for p in sorted(Path(os.environ["ALFWORLD_DATA"]).glob("json_2.1.1/train/" + pattern + "/*/game.tw-pddl")):
        if json.loads(p.read_text()).get("solvable"):
            yield p


def start(path):
    env = textworld.start(str(path), textworld.EnvInfos(facts=True, won=True, admissible_commands=True))
    d = Demangler(game_infos=env._entity_infos)
    for i in env._entity_infos.values():
        i.name = d.demangle_alfred_name(i.id)
    return env


def inspect():
    p = next(games("pick_and_place_simple-*-Fridge-*"))
    env = start(p)
    s = env.reset()
    goal = s.feedback.split("Your task is to: ")[-1]
    print(
        json.dumps(
            dict(
                alfworld=version("alfworld"),
                textworld=version("textworld"),
                game="/".join(p.parts[-3:]),
                reset=list(s),
                goal=goal,
                count=len(s.facts),
                ids={k: v.name for k, v in env._entity_infos.items() if v.name in ("fridge 1", "bowl 1")},
            )
        )
    )
    for cmd in ["go to fridge 1", "open fridge 1", "open fridge 1", "close fridge 1"] + json.loads(
        p.read_text()
    )["walkthrough"]:
        before = snapshot(s.facts)
        s, _, done = env.step(cmd)
        after = snapshot(s.facts)
        assert len(s.facts) == len(s["_facts"])
        print(
            json.dumps(
                dict(
                    action=cmd,
                    step=list(s),
                    feedback=s.feedback,
                    added=sorted(after - before),
                    removed=sorted(before - after),
                    labels=labels(goal, cmd, before, after, ["holds", "opened", "inreceptacle"]),
                    done=done,
                )
            )
        )
        if done:
            break
    env.close()


if __name__ == "__main__":
    inspect()
