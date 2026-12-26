import copy
import os
from pathlib import Path

import pytest
import torch
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

from .alignment import feedback, normalize_targets, read_states, span, vector_head, vector_loss
from .facts import labels, queries
from .gain import Progress, Record, bonus, bucket, expand, gain, objective
from .worker import capture, encode, teacher_loss

torch.set_num_threads(2)


def test_position_and_grad():
    torch.manual_seed(11)
    model = Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=4,
            num_attention_heads=2,
            num_key_value_heads=2,
        )
    ).eval()
    frozen = copy.deepcopy(model).requires_grad_(False)
    ids = torch.tensor([[0, 1, 2, 3, 4, 5], [1, 2, 6, 7, 8, 0]])
    mask = ids.ne(0)
    pos = mask.long().cumsum(1).sub(1).clamp_min(0)
    spans = torch.tensor([[2, 4], [1, 3]])
    h = vector_head(16)
    with capture(model) as x:
        logits = model(ids, attention_mask=mask, position_ids=pos).logits
    r = read_states(x[0], mask, spans)
    torch.testing.assert_close(r, read_states(x[0][mask][None], mask, spans, True))
    torch.testing.assert_close(logits, model(ids, attention_mask=mask, position_ids=pos).logits)
    for seq in [[1, 2, 3], [1, 2, 3, 12, 13]]:
        with capture(model) as hidden:
            model(torch.tensor([seq]))
        torch.testing.assert_close(hidden[0][0, 2], r[0], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(h(hidden[0][0, 2]), h(r[0]), atol=1e-5, rtol=1e-5)
    data = dict(input_ids=ids, attention_mask=mask, position_ids=pos)
    y, valid, center = normalize_targets(encode(frozen, data, True), torch.ones(2, dtype=torch.bool))
    assert valid.all() and not y.requires_grad
    assert vector_loss(h, r, y, ~valid) == 0
    vector_loss(h, r, y, valid).backward()
    assert all(
        any(p.grad is not None and p.grad.norm() > 0 for p in module.parameters()) for module in [h, model]
    )
    assert all(p.grad is None for p in frozen.parameters())
    assert not normalize_targets(center[None], torch.tensor([True]), center)[1].any()
    data.update(action_span=spans, feedback_ids=ids, feedback_len=torch.tensor([2, 0]))
    loss = teacher_loss(model, data)
    assert loss.isfinite()
    loss.backward()


def test_tokens():
    path = Path(os.environ.get("TOKENIZER_JSON", "../qwen-tokenizer/tokenizer.json"))
    if not path.exists():
        pytest.skip("set TOKENIZER_JSON for real Qwen BPE")
    tok = PreTrainedTokenizerFast(tokenizer_file=str(path))
    cmd = "open fridge 1"
    ids = tok.encode("<think>go</think><action>" + cmd + "</action>")
    a, b = span(tok, ids, cmd)
    assert tok.decode(ids[a:b]) == cmd
    assert span(tok, ids, "open fridge 2") is None
    assert span(tok, ids + ids, cmd) is None
    assert span(tok, tok.encode(cmd), cmd) is None
    body, cut = feedback(tok, "> " + cmd + "\nNothing happens.\nreward: 10", cmd)
    assert tok.decode(body) == "Nothing happens." and not cut
    assert len(feedback(tok, " hi" * 700, cmd)[0]) == 512


def test_terminal():
    from exp.rollout import SpidTrajectoryCollector

    row = {"history": [1], "admissibles": ["open fridge 1"]}
    SpidTrajectoryCollector.record_transition(
        row, {"anchor": ["reset"]}, {"final_observation": "won", "executed_action": "open fridge 1"}, 0, 3, True
    )
    assert row["next_obs"] == "won" and row["history"] == [1] and row["admissibles"] == [row["executed_action"]]
    SpidTrajectoryCollector.record_transition(row, {"anchor": ["last"]}, {}, 0, 4, False)
    assert row["next_obs"] == "last"


def test_facts():
    goal = "clean apple and put in fridge"
    pre = {("holds", "agent", "apple 1"), ("openable", "fridge 1"), ("isclean", "apple 2")}
    post = pre | {("isclean", "apple 1")}

    def ys(cmd, b, a):
        return [label[2] for label in labels(goal, cmd, b, a, ["holds", "isclean", "inreceptacle"])]

    assert ys("clean apple 1 with sinkbasin 1", pre, post) == [2]
    assert ys("clean apple 1 with sinkbasin 1", post, post) == [1]
    assert ys(
        "move apple 1 to fridge 1",
        post,
        {("atlocation", "agent", "x"), ("inreceptacle", "apple 1", "fridge 1")},
    ) == [0, 2]
    assert ys("open fridge 1", None, post) == [-100]
    assert not queries(goal, "bad") and not queries(goal, "open drawer 1")


@pytest.mark.parametrize(
    "rewards,scores,s,beta,out",
    [
        ([0] * 3, [0.02, 0, None], 0.04, 0.1, [0.025, -0.025, 0]),
        ([0, 1], [1, 0], 1, 0.1, [0, 0]),
        ([0, 0], [1, 1], 1, 0.1, [0, 0]),
        ([0, 0], [1, None], 1, 0.1, [0, 0]),
        ([0, 0], [None, None], 1, 0.1, [0, 0]),
        ([0, 0], [1, 0], 1, 0, [0, 0]),
        ([0, 0], [1, 0], None, 0.1, [0, 0]),
        ([0, 0], [float("nan"), 0], 1, 0.1, [0, 0]),
    ],
)
def test_bonus(rewards, scores, s, beta, out):
    assert bonus(rewards, scores, s, beta) == pytest.approx(out)


def rec(i, y, instance="a"):
    return Record(instance, "f", instance, str(i), 0, "open fridge 1", str(i), (1,), (0,), [(5, 0, y)])


def test_gain():
    p = Progress(8, 11)
    rows = [rec(i, i) for i in range(3)]
    x = torch.randn(8, requires_grad=True)
    features = {r.key: x for r in rows}
    q = expand(rows[:1])
    base = objective(p.head, q, features, stratified=True).detach()
    before = copy.deepcopy(p.head.state_dict())

    def score(i, eta):
        return gain(p.head, [rows[i]], q, features, base, eta)["B"]

    assert score(0, 0) == 0 and score(0, 0.01) > 0 and score(2, 0.01) < 0
    assert [score(i, 0.01) for i in range(3)] == [score(i, 0.01) for i in reversed(range(3))][::-1]
    g = torch.autograd.grad(objective(p.head, q, features), tuple(p.head.parameters()))
    assert score(0, 0.00001) == pytest.approx(float(sum(v.square().sum() for v in g)) * 0.00001, rel=0.02)
    assert x.grad is None and not p.opt.state
    for k, v in p.head.state_dict().items():
        assert torch.equal(v, before[k])


def test_history():
    p = Progress(8, 11)
    ids = [str(i) for i in range(100) if bucket(str(i)) == 0][:3]
    fit = next(str(i) for i in range(100) if bucket(str(i)))
    p.commit([rec(i, i % 3, ids[i % 3]) for i in range(60)] + [rec(100 + i, i % 3, fit) for i in range(128)])
    assert not {r.instance for r in p.fit} & {r.instance for r in p.q}
    val = rec(2, 1)
    val.split = "test"
    with pytest.raises(ValueError):
        p.commit([val])
    g = {"g": {"t1": (0, [rec(400, 1, ids[0])]), "t2": (0, [rec(401, 2, ids[0])])}}
    q, reason = p.sample([rec(0, 1, ids[0])])
    assert not reason and all(r.instance != ids[0] and r.prefix != "0" for r, _ in q)

    def encode_rows(rows):
        return {r.key: torch.ones(8) for r in rows}

    p.samples = [0.001] * 127
    assert not any(p.run(g, encode_rows)[0].values()) and p.scale
    restored = copy.deepcopy(p)
    assert p.run(g, encode_rows) == restored.run(g, encode_rows)


def test_baseline_equivalence(tmp_path):
    import hashlib
    import importlib.util

    from verl.trainer.ppo import core_algos

    path = Path("../EnvRL-original/verl/trainer/ppo/core_algos.py")
    if not path.exists():
        # A standalone clone has no sibling worktree. Pin the upstream bytes
        # before evaluating the same GRPO functions under a separate module.
        path = tmp_path / "core_algos.py"
        path.write_bytes(Path(core_algos.__file__).read_bytes())
    assert hashlib.sha256(path.read_bytes()).hexdigest() == "5043f97b87b00ab5c5d907022ea6cf148b935fdb71c37222a3f9c33ccfaf1dc6"
    spec = importlib.util.spec_from_file_location("original_core", path)
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    mask = torch.tensor([[1.0, 1.0], [1.0, 0.0]])
    rewards = torch.tensor([[0.0, 1.0], [0.0, 0.0]])
    old = torch.tensor([[-0.5, -0.6], [-0.7, 0.0]])
    new = old + 0.05

    def compute(module):
        a, _ = module.compute_grpo_outcome_advantage(rewards, mask, [0, 0], [1, 2])
        return a, module.compute_policy_loss(old, new, a, mask, cliprange=0.2)

    torch.testing.assert_close(compute(original), compute(core_algos), atol=0, rtol=0)


def test_auc():
    from .report import auc

    assert auc([(0, 0), (4, 1), (8, 0)], 6) == pytest.approx((3.5 / 6, 0.5))
    with pytest.raises(ValueError):
        auc([(0, 0), (4, 1)], 6)


def test_alfworld_wrapper():
    if not os.environ.get("ALFWORLD_DATA"):
        pytest.skip("set ALFWORLD_DATA")
    import json

    import yaml

    from agent_system.environments.env_package.alfworld import alfworld_projection
    from agent_system.environments.env_package.alfworld.alfworld.agents.environment.alfred_tw_env import (
        AlfredTWEnv,
    )

    from .probe import games

    p = next(games("pick_and_place_simple-*-Fridge-*"))
    cfg = yaml.safe_load(
        Path("agent_system/environments/env_package/alfworld/configs/config_tw.yaml").read_text()
    )
    cfg["dataset"]["data_path"] = str(p.parent)
    cfg["env"]["train_facts"] = True
    env = AlfredTWEnv(cfg).init_env(1)
    obs, info = env.reset()
    assert len(info["facts"][0]) > 0 and info["extra.gamefile"][0] == str(p)
    for cmd in json.loads(p.read_text())["walkthrough"]:
        raw = "<think>test</think><action>" + cmd + "</action>"
        actions, valids = alfworld_projection([raw], info["admissible_commands"])
        assert actions == [cmd] and valids == [1]
        obs, _, done, info = env.step(actions)
    assert done[0] and info["won"][0] and obs[0] and info["facts"][0]
    env.close()


def test_driver_reordered_group_and_resume(tmp_path):
    from types import SimpleNamespace

    import numpy as np
    from omegaconf import OmegaConf

    from verl import DataProto

    from .driver import Driver

    path = Path(os.environ.get("TOKENIZER_JSON", "../qwen-tokenizer/tokenizer.json"))
    if not path.exists():
        pytest.skip("set TOKENIZER_JSON")
    tok = PreTrainedTokenizerFast(tokenizer_file=str(path))
    cfg = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "model": {"path": "tiny"},
                "actor": {"gain_mode": "gain", "prediction": "vector", "interaction_budget": 100},
            },
            "env": {"seed": 11, "rollout": {"n": 2}},
            "trainer": {"default_local_dir": str(tmp_path)},
        }
    )

    class Local:
        world_size = 2

        def encode_prefix(self, batch):
            assert len(batch) % 2 == 0
            x = batch.batch["input_ids"].sum(1).float()
            return DataProto.from_dict(tensors={"features": torch.stack([(x + i).sin() for i in range(8)], 1)})

    trainer = SimpleNamespace(
        config=cfg, tokenizer=tok, global_steps=0, actor_rollout_wg=Local(), ref_policy_wg=Local()
    )
    driver = Driver(trainer)
    trainer.global_steps = 1
    p = driver.progress = Progress(8, 11)
    qids = [str(i) for i in range(100) if bucket(str(i)) == 0][:3]
    fit = next(str(i) for i in range(100) if bucket(str(i)))
    p.commit([rec(i, i % 3, qids[i % 3]) for i in range(60)] + [rec(100 + i, i % 3, fit) for i in range(128)])
    p.scale = 1.0
    ids = torch.tensor([tok.encode("<action>open fridge 1</action>")] * 3)
    t = dict(
        input_ids=ids,
        responses=ids,
        attention_mask=torch.ones_like(ids),
        position_ids=torch.arange(ids.size(1)).repeat(3, 1),
        advantages=torch.zeros_like(ids).float(),
        response_mask=torch.ones_like(ids),
    )
    t["response_mask"][:, -1] = 0
    n = dict(
        traj_uid=["b", "a", "b"],
        uid=["g"] * 3,
        step_id=[0, 0, 0],
        episode_rewards=[0] * 3,
        executed_action=["open fridge 1"] * 3,
        next_obs=["x", "y", "x"],
        training_record=[dict(game="f-scene/inst/game.tw-pddl", labels=[(5, 0, v)]) for v in [2, 1, 2]],
    )
    data = DataProto.from_dict(tensors=t, non_tensors={k: np.array(v, dtype=object) for k, v in n.items()})
    driver.prepare(trainer, data, {})
    assert driver.actions == 2 and len(driver.pending) == 2 and "training_record" not in data.non_tensor_batch
    assert data.batch["prediction_valid"].tolist() == [True, True, False]
    adv = data.batch["advantages"]
    assert (
        adv[0, 0] != 0 and not adv[:, -1].any() and torch.equal(adv[0], adv[2]) and torch.equal(adv[0], -adv[1])
    )
    driver.commit()
    (tmp_path / "global_step_1").mkdir()
    driver.save(1)
    restored = Driver(trainer)
    assert (
        restored.actions == 2 and torch.equal(restored.center, driver.center) and restored.progress.steps == 10
    )
