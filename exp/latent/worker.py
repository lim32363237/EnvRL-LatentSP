"""Qwen2 text only. Never bypass the wrapped FSDP root."""

import math
from contextlib import contextmanager

import torch
import torch.distributed as dist
from torch.nn import functional as F

from .alignment import read_states, vector_head, vector_loss


@contextmanager
def capture(model, target=False):
    decoder = model.model
    values = []
    if target:
        layer = decoder.layers[math.ceil(0.75 * len(decoder.layers)) - 1]
        hook = layer.register_forward_hook(
            lambda m, args, out: values.append(out[0] if isinstance(out, tuple) else out)
        )
    else:
        hook = decoder.norm.register_forward_pre_hook(lambda m, args: values.append(args[0]))
    try:
        yield values
    finally:
        hook.remove()


@torch.no_grad()
def encode(model, data, target):
    model.eval()
    outputs = []
    # One unpadded sequence per forward, identical call count across ranks.
    for ids, mask, pos in zip(data["input_ids"], data["attention_mask"], data["position_ids"]):
        with capture(model, target) as states:
            model(input_ids=ids[mask.bool()][None], position_ids=pos[mask.bool()][None], use_cache=False)
        x = states[0][0].float()
        outputs.append(x.mean(0) if target else x[-1].clone())
    return torch.stack(outputs)


def teacher_loss(model, data):
    losses = []
    for ids, mask, span, body, n in zip(
        data["input_ids"],
        data["attention_mask"],
        data["action_span"],
        data["feedback_ids"],
        data["feedback_len"],
    ):
        prefix = ids[: span[1]][mask[: span[1]].bool()]
        target = body[: max(1, int(n))]
        seq = torch.cat((prefix, target))[None]
        logits = model(
            input_ids=seq, position_ids=torch.arange(seq.size(1), device=ids.device)[None], use_cache=False
        ).logits
        loss = F.cross_entropy(logits[0, len(prefix) - 1 : -1].float(), target)
        losses.append(loss * (n > 0))
    return torch.stack(losses).sum()


class Auxiliary:
    def __init__(self, config, model, device):
        self.mode = config.get("prediction", "")
        if (
            self.mode not in ("text", "vector", "mean", "raw")
            or config.use_dynamic_bsz
            or config.get("ulysses_sequence_parallel_size", 1) != 1
        ):
            raise ValueError("requires static text microbatches and sequence parallel size 1")
        self.head = None
        if self.mode != "text":
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(config.get("head_seed", 11))
                self.head = vector_head(model.config.hidden_size).to(device)
            for p in self.head.parameters():
                dist.broadcast(p.data, 0)
            self.optimizer = torch.optim.AdamW(self.head.parameters(), lr=1e-4, weight_decay=0)

    def begin(self, batch):
        self.count = batch["prediction_valid"].long().sum().to(torch.cuda.current_device())
        dist.all_reduce(self.count)
        if self.head is not None:
            self.optimizer.zero_grad(set_to_none=True)

    def forward(self, actor, data, temperature, entropy):
        kwargs = dict(micro_batch=data, temperature=temperature, calculate_entropy=entropy)
        if not self.count:
            return (*actor._forward_micro_batch(**kwargs), None)
        if self.mode == "text":
            # Backprop this independent forward before running the FSDP root again.
            loss = teacher_loss(actor.actor_module, data) * dist.get_world_size() / self.count
            (loss * actor.prediction_weight).backward()
            return (*actor._forward_micro_batch(**kwargs), loss.detach())
        with capture(actor.actor_module) as states:
            out = actor._forward_micro_batch(**kwargs)
        r = read_states(
            states[0],
            data["attention_mask"],
            data["action_span"],
            actor.use_remove_padding,
            self.mode == "mean",
        )
        if not r.requires_grad:
            raise RuntimeError("detached action states")
        loss = vector_loss(self.head, r, data["feedback_target"], data["prediction_valid"])
        return (*out, loss * dist.get_world_size() / self.count)

    def step(self, grad_norm):
        if self.head is None or not self.count:
            return
        for p in self.head.parameters():
            dist.all_reduce(p.grad)
            p.grad.div_(dist.get_world_size())
        norm = torch.nn.utils.clip_grad_norm_(self.head.parameters(), 1.0)
        if torch.isfinite(norm) and torch.isfinite(grad_norm):
            self.optimizer.step()
