"""Restricted final decision on an ALFWorld training game, for CPU gradient checks only."""

import argparse
import json
import random
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from exp.aux_loss_utils import create_inverse_dynamics_messages, create_state_prediction_messages
from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage, compute_policy_loss

from .alignment import feedback, normalize_targets, span, vector_head, vector_loss
from .probe import games, start
from .worker import capture, teacher_loss


def run(path):
    torch.set_num_threads(4)
    torch.manual_seed(11)
    random.seed(11)
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    policy = (
        AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32, local_files_only=True)
        .eval()
        .requires_grad_(False)
    )
    p = next(games("pick_and_place_simple-*-Fridge-*"))
    steps = json.loads(p.read_text())["walkthrough"]
    env = start(p)

    def reset():
        goal = env.reset().feedback.split("Your task is to: ")[-1]
        history = []
        for cmd in steps[:-1]:
            history.append((env.state.feedback, cmd))
            env.step(cmd)
        return goal, history[-2:], env.state.feedback, list(env.state.admissible_commands)

    goal, history, obs, pool = reset()
    prompt = goal + "\n" + obs + "\n<action>"
    ids = tok.encode(prompt, add_special_tokens=False)
    verbs = ["move", "take"]
    vocab = [tok.encode(v, add_special_tokens=False)[0] for v in verbs]
    with torch.no_grad():
        old = (policy(torch.tensor([ids]), logits_to_keep=1).logits[0, -1, vocab] / 4).log_softmax(0)
        choices = torch.multinomial(old.exp(), 8, replacement=True)
    assert len(set(choices.tolist())) == 2
    rows = []
    for i in choices:
        assert reset()[2] == obs
        action = steps[-1] if not i else "take bowl 1 from fridge 1"
        seq = tok.encode(prompt + action + "</action>", add_special_tokens=False)
        a, b = span(tok, seq, action)
        assert seq[:a] == ids and seq[a] == vocab[i]
        s, _, _ = env.step(action)
        rows.append((action, s.feedback, float(s.won), seq[:b]))
    env.close()
    rewards = torch.tensor([[r[2]] for r in rows])
    mask = torch.ones_like(rewards)
    adv, _ = compute_grpo_outcome_advantage(rewards, mask, [0] * len(rows), list(range(len(rows))))
    print(
        json.dumps(
            dict(
                stage="restricted_final_decision",
                game=p.parent.name,
                choices=choices.tolist(),
                rewards=rewards.flatten().tolist(),
                advantages=adv.flatten().tolist(),
            )
        ),
        flush=True,
    )
    bodies = [feedback(tok, r[1], r[0])[0] for r in rows]
    vectors = []
    with torch.no_grad():
        for body in bodies:
            with capture(policy, True) as x:
                policy.model(torch.tensor([body]), use_cache=False)
            vectors.append(x[0].mean(1)[0])
    targets, valid, _ = normalize_targets(torch.stack(vectors), torch.ones(len(rows), dtype=torch.bool))
    layer = policy.model.layers[-1].self_attn.q_proj.requires_grad_(True)
    initial = {k: v.detach().clone() for k, v in layer.state_dict().items()}
    head = vector_head(policy.config.hidden_size)
    for arm in ["R", "EnvRL-SP", "EnvRL", "T", "V"]:
        started = time.monotonic()
        with torch.no_grad():
            layer.load_state_dict(initial)
        opt = torch.optim.AdamW(
            [dict(params=layer.parameters(), lr=1e-6), dict(params=head.parameters(), lr=1e-4)], weight_decay=0
        )
        opt.zero_grad(set_to_none=True)
        logp = (policy(torch.tensor([ids]), logits_to_keep=1).logits[0, -1, vocab] / 4).log_softmax(0)
        pg = compute_policy_loss(old[choices, None], logp[choices, None], adv, mask, cliprange=0.2)[0]
        pg.backward()
        pg_norm = float(layer.weight.grad.norm())
        aux = 0.0
        for i, (cmd, obs2, _, seq) in enumerate(rows):
            if arm == "R":
                continue
            if arm.startswith("EnvRL"):
                kwargs = dict(
                    history_pairs=history,
                    current_obs=obs,
                    action=cmd,
                    next_obs=obs2,
                    step_number=len(steps),
                    history_start_step=len(steps) - 2,
                    task=None,
                )
                messages = [create_state_prediction_messages(**kwargs)]
                if arm == "EnvRL":
                    messages.append(create_inverse_dynamics_messages(**kwargs, admissible_actions=pool.copy()))
                for m in messages:
                    tokens = tok.apply_chat_template(m, tokenize=True, return_tensors="pt")
                    loss = policy(tokens, labels=tokens, use_cache=False).loss * 0.2 / len(rows)
                    loss.backward()
                    aux += float(loss.detach())
                continue
            tokens = torch.tensor([seq])
            if arm == "T":
                loss = teacher_loss(
                    policy,
                    dict(
                        input_ids=tokens,
                        attention_mask=torch.ones_like(tokens),
                        action_span=torch.tensor([[len(ids), len(seq)]]),
                        feedback_ids=torch.tensor([bodies[i]]),
                        feedback_len=torch.tensor([len(bodies[i])]),
                    ),
                )
            else:
                with capture(policy) as states:
                    policy.model(tokens, use_cache=False)
                loss = vector_loss(head, states[0][:, -1], targets[i : i + 1], valid[i : i + 1])
            loss = loss * 0.1 / len(rows)
            loss.backward()
            aux += float(loss.detach())
        norm = torch.nn.utils.clip_grad_norm_(list(layer.parameters()) + list(head.parameters()), 1.0)
        opt.step()
        assert pg_norm > 0 and not torch.equal(layer.weight, initial["weight"])
        print(
            json.dumps(
                dict(
                    arm=arm,
                    pg_norm=pg_norm,
                    weighted_aux=aux,
                    combined_norm=float(norm),
                    seconds=time.monotonic() - started,
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    run(parser.parse_args().model)
