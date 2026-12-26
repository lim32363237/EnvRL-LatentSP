"""Driver-only training state. Feature callbacks always use the current old policy."""

import math
import random
from collections import defaultdict, deque
from dataclasses import dataclass
from hashlib import sha256

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class Record:
    instance: str
    family: str
    scene: str
    trajectory: str
    step: int
    action: str
    prefix: str
    tokens: tuple
    positions: tuple
    labels: list
    split: str = "train"

    @property
    def key(self):
        return self.trajectory, self.step


def bucket(instance):
    return int(sha256(instance.encode()).hexdigest()[:8], 16) % 5


class Outcome(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.predicate = nn.Embedding(7, 32)
        self.role = nn.Embedding(2, 16)
        self.net = nn.Sequential(nn.Linear(d + 48, 256), nn.SiLU(), nn.Linear(256, 3))

    def forward(self, x, p, r):
        return self.net(torch.cat([self.norm(x.detach().float()), self.predicate(p), self.role(r)], 1))


def objective(head, items, features, params=None, stratified=False):
    # items are (action record, query index). Each action or Q stratum has equal mass.
    groups = {}
    rows = []
    for rec, i in items:
        p, r, y, *_ = rec.labels[i]
        key = (rec.action.split()[0], p, y) if stratified else rec.key
        rows.append((p, r, y, groups.setdefault(key, len(groups))))
    p, r, y, index = torch.tensor(rows).T
    inputs = (torch.stack([features[rec.key] for rec, _ in items]), p, r)
    logits = head(*inputs) if params is None else torch.func.functional_call(head, params, inputs)
    ce = F.cross_entropy(logits, y, reduction="none")
    return (ce / index.bincount()[index]).sum() / len(groups)


def expand(records):
    return [(r, i) for r in records for i, label in enumerate(r.labels) if label[2] != -100]


def gain(head, trajectory, q, features, base, eta=0.01, self_score=False):
    items = expand(trajectory)
    if not items:
        return None
    loss = objective(head, items, features)
    params = dict(head.named_parameters())
    grads = torch.autograd.grad(loss, tuple(params.values()))
    with torch.no_grad():
        new = {k: w - eta * g for (k, w), g in zip(params.items(), grads)}
        after = objective(head, items if self_score else q, features, new, not self_score)
        before = loss if self_score else base
        return dict(
            B=float(before - after),
            before=float(before),
            after=float(after),
            loss=float(loss),
            norm=float(abs(eta) * sum(g.square().sum() for g in grads).sqrt()),
            actions=len({r.key for r, _ in items}),
        )


def bonus(rewards, scores, scale, beta=0.1):
    out = [0.0] * len(scores)
    valid = [i for i, v in enumerate(scores) if v is not None]
    if any(rewards) or len(valid) < 2 or not scale or not all(math.isfinite(scores[i]) for i in valid):
        return out
    u = [min(1.0, max(-1.0, scores[i] / scale)) for i in valid]
    for i, v in zip(valid, u):
        out[i] = beta * (v - sum(u) / len(u))
    return out


class Progress:
    def __init__(self, d, seed):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.head = Outcome(d)
        self.opt = torch.optim.AdamW(self.head.parameters(), lr=0.001, weight_decay=0)
        self.fit, self.q = deque(maxlen=4096), deque(maxlen=4096)
        self.rng, self.draw, self.perm = [random.Random(seed + i) for i in range(3)]
        self.steps = 0
        self.samples = []
        self.scale = None

    def commit(self, records):
        for rec in records:
            if rec.split != "train":
                raise ValueError("only training records may enter history")
            if expand([rec]):
                (self.fit if bucket(rec.instance) else self.q).append(rec)

    def sample(self, current):
        strata = defaultdict(list)
        blocked = {r.prefix for r in current}
        ids = {r.trajectory for r in current}
        for rec, i in expand(self.q):
            if (
                rec.family != current[0].family
                or rec.instance == current[0].instance
                or rec.scene == current[0].scene
                or rec.trajectory in ids
                or rec.prefix in blocked
            ):
                continue
            p, _, y, *_ = rec.labels[i]
            strata[rec.action.split()[0], p, y].append((rec, i))
        for rows in strata.values():
            self.draw.shuffle(rows)
        keys = list(strata)
        self.draw.shuffle(keys)
        q = []
        while len(q) < 64 and keys:
            for key in keys:
                q.append(strata[key].pop())
                if len(q) == 64:
                    break
            keys = [k for k in keys if strata[k]]
        if len(q) < 16:
            return q, "few_queries"
        if len({r.instance for r, _ in q}) < 2:
            return q, "few_instances"
        if len({r.labels[i][2] == 1 for r, i in q}) < 2:
            return q, "missing_class"
        return q, None

    def run(self, groups, encode, mode="gain", eta=0.01, beta=0.1):
        """groups maps uid -> trajectory -> (external reward, list of records)."""
        if len(self.fit) < 128:
            return {}, {"reason": "cold_start", "fit": len(self.fit)}
        batches = [self.rng.sample(list(self.fit), 32) for _ in range(10)]
        needed = {r.key: r for b in batches for r in b}
        report = {}
        plans = {}
        for uid, group in groups.items():
            records = [r for _, rs in group.values() for r in rs]
            if not records:
                report[uid] = {"reason": "no_records"}
                continue
            if len({(r.instance, r.scene, r.family) for r in records}) != 1:
                raise ValueError("mixed initial conditions")
            q, reason = self.sample(records)
            report[uid] = dict(reason=reason, q=[(*r.key, i) for r, i in q], scale=self.scale)
            if reason:
                continue
            plans[uid] = q
            needed.update({r.key: r for r in records + [r for r, _ in q]})
        features = encode(list(needed.values()))
        for b in batches:
            self.opt.zero_grad(set_to_none=True)
            loss = objective(self.head, expand(b), features)
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite F loss")
            loss.backward()
            self.opt.step()
            self.steps += 1
        result = {}
        for uid, q in plans.items():
            group = groups[uid]
            with torch.no_grad():
                base = objective(self.head, q, features, stratified=True)
            details = {
                tid: gain(self.head, rs, q, features, base, eta, mode == "self")
                for tid, (_, rs) in group.items()
            }
            if not torch.isfinite(base) or any(
                d and not all(map(math.isfinite, d.values())) for d in details.values()
            ):
                report[uid]["reason"] = "nonfinite"
                continue
            scores = [d["B"] if d else None for d in details.values()]
            valid = [x for x in scores if x is not None]
            rewards = [x[0] for x in group.values()]
            if not any(rewards) and len(valid) >= 2 and self.scale is None:
                self.samples.extend(map(abs, valid))
            if mode == "perm":
                self.perm.shuffle(valid)
                scores = [valid.pop() if x is not None else None for x in scores]
            added = bonus(rewards, scores, self.scale, 0 if mode == "shadow" else beta)
            result.update(zip(group, added))
            report[uid].update(details=details, added=dict(zip(group, added)))
        if self.scale is None and len(self.samples) >= 128 and max(self.samples) > 0:
            self.scale = max(float(torch.tensor(self.samples, dtype=torch.float64).quantile(0.9)), 1e-6)
        return result, report
