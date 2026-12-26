"""CPU integration diagnostic. Restricted two-verb policy, scripted historical training data."""

import argparse
import copy
import json
import resource
import time
from collections import Counter

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage, compute_policy_loss

from .alignment import feedback, normalize_targets, span, vector_head, vector_loss
from .facts import labels, snapshot
from .gain import Progress, Record
from .probe import games, start
from .worker import capture


def run(path):
    torch.manual_seed(11)
    torch.set_num_threads(4)
    started = time.monotonic()
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    policy = (
        AutoModelForCausalLM.from_pretrained(path, local_files_only=True, torch_dtype=torch.float32)
        .eval()
        .requires_grad_(False)
    )
    target = (
        AutoModelForCausalLM.from_pretrained(path, local_files_only=True, torch_dtype=torch.float32)
        .eval()
        .requires_grad_(False)
    )
    d = policy.config.hidden_size
    head = vector_head(d)
    progress = Progress(d, 11)
    paths = iter(games("pick_cool_then_place_in_recep-*"))
    visited = []
    counts = Counter()
    cache = {}

    def features(records):
        with torch.no_grad():
            for r in records:
                if r.tokens not in cache:
                    with capture(policy) as values:
                        policy.model(torch.tensor([r.tokens]), use_cache=False)
                    cache[r.tokens] = values[0][0, -1].clone()
        return {r.key: cache[r.tokens] for r in records}

    def setup():
        for p in paths:
            visited.append("/".join(p.parts[-3:-1]))
            env = start(p)
            goal = env.reset().feedback.split("Your task is to: ")[-1]
            s, _, _ = env.step("go to fridge 1")
            if "cool" in goal and "open fridge 1" in s.admissible_commands:
                return env, goal, p
            env.close()
        raise RuntimeError("training games exhausted")

    def context(goal, obs):
        return goal + "\n" + obs + "\n<action>"

    def transition(env, goal, p, tid, step, verb):
        before = snapshot(env.state.facts)
        prompt = context(goal, env.state.feedback)
        cmd = verb + " fridge 1"
        ids = tok.encode(prompt + cmd + "</action>", add_special_tokens=False)
        a, b = span(tok, ids, cmd)
        assert tok.decode(ids[a:b]) == cmd
        state, _, _ = env.step(cmd)
        lab = labels(goal, cmd, before, snapshot(state.facts), ["opened"])
        assert lab and lab[0][2] >= 0
        counts[lab[0][2]] += 1
        instance = "/".join(p.parts[-3:-1])
        rec = Record(
            instance,
            "pick_cool_then_place_in_recep",
            p.parts[-3],
            tid,
            step,
            cmd,
            prompt + cmd,
            tuple(ids[:b]),
            tuple(range(b)),
            lab,
        )
        return rec, state.feedback, float(state.won), [a, b]

    while len(progress.fit) < 128 or len({r.instance for r in progress.q}) < 4:
        env, goal, p = setup()
        rows = [
            transition(env, goal, p, str(p.parent.name), i, verb)[0]
            for i, verb in enumerate(["open", "open", "close", "close"] * 2)
        ]
        progress.commit(rows)
        env.close()
    print(
        json.dumps(dict(stage="scripted_history", F=len(progress.fit), Q=len(progress.q), classes=counts)),
        flush=True,
    )

    def collect(group, online):
        env, goal, p = setup()
        vocab = [tok.encode(x, add_special_tokens=False)[0] for x in ["open", "close"]]
        out = {}
        for i in range(8):
            env.reset()
            s, _, _ = env.step("go to fridge 1")
            prompt = tok.encode(context(goal, s.feedback), add_special_tokens=False)
            if i == 0:
                with torch.no_grad():
                    logits = (
                        policy(torch.tensor([prompt]), use_cache=False, num_logits_to_keep=1).logits[
                            0, -1, vocab
                        ]
                        / 4.0
                    )
                old = logits.log_softmax(0)
            choice = int(torch.multinomial(old.exp(), 1)) if online else i % 2
            tid = f"{group}-{i}"
            rec, obs, reward, bounds = transition(env, goal, p, tid, 0, ["open", "close"][choice])
            assert list(rec.tokens[: len(prompt) + 1]) == prompt + [vocab[choice]]
            out[tid] = (rec, obs, reward, bounds, old[choice], choice, vocab)
        env.close()
        return out

    def group(rows):
        return {k: (v[2], [v[0]]) for k, v in rows.items()}

    calibration = {str(i): collect(i, False) for i in range(16)}
    groups = {k: group(v) for k, v in calibration.items()}
    _, log = progress.run(groups, features)
    print(
        json.dumps(
            dict(
                stage="scripted_calibration",
                n=len(progress.samples),
                scale=progress.scale,
                fit_steps=progress.steps,
            )
        ),
        flush=True,
    )
    assert progress.scale
    progress.commit([x[0] for rows in calibration.values() for x in rows.values()])
    rows = collect("online", True)
    print(json.dumps(dict(stage="training_instances", ids=visited)), flush=True)
    for mode, eta in [("gain", 0.001), ("gain", 0.1), ("perm", 0.01), ("self", 0.01)]:
        trial = copy.deepcopy(progress)
        if mode == "self":
            trial.scale = None
            trial.samples = []
        _, stats = trial.run({"online": group(rows)}, features, mode=mode, eta=eta)
        print(
            json.dumps(
                dict(
                    stage="offline_score_only",
                    mode=mode,
                    eta=eta,
                    scores=[v["B"] for v in stats["online"]["details"].values()],
                )
            ),
            flush=True,
        )
    plus, log = progress.run({"online": group(rows)}, features)
    print(json.dumps(dict(stage="score", log=log)), flush=True)
    rewards = torch.tensor([[r[2]] for r in rows.values()])
    mask = torch.ones_like(rewards)
    ext, _ = compute_grpo_outcome_advantage(rewards, mask, ["online"] * len(rows), list(rows))
    adv = ext + torch.tensor([[plus.get(t, 0.0)] for t in rows])
    assert adv.abs().max() > 0
    vectors = []
    with torch.no_grad():
        for r, obs, *_ in rows.values():
            body, _ = feedback(tok, obs, r.action)
            with capture(target, True) as values:
                target.model(torch.tensor([body]), use_cache=False)
            vectors.append(values[0][0].float().mean(0))
    y, valid, _ = normalize_targets(torch.stack(vectors), torch.ones(len(rows), dtype=torch.bool))
    block = policy.model.layers[-1].requires_grad_(True)
    opt = torch.optim.AdamW(
        [dict(params=block.parameters(), lr=1e-6), dict(params=head.parameters(), lr=1e-4)], weight_decay=0
    )
    trace = []
    for i, (r, obs, reward, bounds, old, choice, vocab) in enumerate(rows.values()):
        with capture(policy) as values:
            hidden = policy.model(torch.tensor([r.tokens]), use_cache=False).last_hidden_state
        lp = (policy.lm_head(hidden[0, bounds[0] - 1])[vocab] / 4.0).log_softmax(0)[choice]
        assert torch.isclose(old, lp.detach(), atol=1e-4)
        pg = compute_policy_loss(old.view(1, 1), lp.view(1, 1), adv[i : i + 1], mask[i : i + 1], cliprange=0.2)[
            0
        ]
        sp = vector_loss(head, values[0][:, -1], y[i : i + 1], valid[i : i + 1])
        (pg / len(rows) + 0.1 * sp / valid.sum()).backward()
        trace.append(
            dict(
                id=r.key,
                command=r.action,
                span=bounds,
                labels=r.labels,
                old=float(old),
                adv=float(adv[i]),
                mask=[1],
                sp=float(sp.detach()),
            )
        )
    norm = float(torch.nn.utils.clip_grad_norm_(block.parameters(), 1.0))
    head_norm = float(torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0))
    assert norm > 0 and head_norm > 0 and not any(p.grad is not None for p in target.parameters())
    before = block.self_attn.q_proj.weight.detach().clone()
    opt.step()
    assert not torch.equal(before, block.self_attn.q_proj.weight)
    print(
        json.dumps(
            dict(
                stage="restricted_cpu_update",
                trace=trace,
                backbone_norm=norm,
                head_norm=head_norm,
                seconds=time.monotonic() - started,
                peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    run(parser.parse_args().model)
