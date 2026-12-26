"""Only call on the training side. The predicate allowlist is explicit."""

import re

PREDICATES = ("holds", "inreceptacle", "isclean", "ishot", "iscool", "opened", "ison")


def snapshot(facts):
    if facts is None:
        return None

    def normalize(v):
        name = v.name.lower().strip()
        return "agent" if v.type == "agent" else name

    return frozenset((f.name.lower(), *(normalize(v) for v in f.arguments)) for f in facts)


def queries(goal, command):
    goal = goal.lower()
    m = re.fullmatch(r"(\w+) ([a-z]+ \d+)(?: (from|in/on|in|on|with|to) ([a-z]+ \d+))?", command)
    if not m:
        return []
    verb, obj, prep, dest = m.groups()
    name = obj.split()[0]
    related = bool(re.search(r"\b" + name + r"s?\b", goal))
    if verb in ("open", "close"):
        if related or (name == "microwave" and "heat" in goal) or (name == "fridge" and "cool" in goal):
            return [("opened", obj)]
    if not related:
        return []
    if verb in ("use", "toggle"):
        return [("ison", obj)]
    if verb in ("clean", "heat", "cool") and verb in goal:
        return [({"clean": "isclean", "heat": "ishot", "cool": "iscool"}[verb], obj)]
    if verb in ("take", "put", "move"):
        result = [("holds", "agent", obj)]
        if dest and prep in ("from", "to", "in/on", "in", "on"):
            result.append(("inreceptacle", obj, dest))
        return result
    return []


def labels(goal, command, before, after, complete):
    result = []
    for q in queries(goal, command):

        def known(state, q=q):
            return state is not None and (
                q in state or (q[0] in complete and all(any(x in fact[1:] for fact in state) for x in q[1:]))
            )

        value = 1 + int(q in after) - int(q in before) if known(before) and known(after) else -100
        result.append((PREDICATES.index(q[0]), int(q[0] == "inreceptacle"), value, q))
    return result
