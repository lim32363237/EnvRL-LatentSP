"""All spans are half-open, in the original padded policy input."""

import re

import torch
from torch import nn
from torch.nn import functional as F


def span(tokenizer, ids, executed):
    decode = lambda x: tokenizer.decode(x, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    text = decode(ids)
    if not executed or text.lower().count("<action>") != 1 or text.lower().count("</action>") != 1:
        return None
    match = re.search(r"<action>(.*?)</action>", text, re.I | re.S)
    if not match or match[1].strip().lower() != executed:
        return None
    start = match.start(1) + len(match[1]) - len(match[1].lstrip())
    end = match.start(1) + len(match[1].rstrip())
    # Never retokenize the response. A merged tag/body token is ineligible.
    bounds = {}
    for i in range(len(ids) + 1):
        prefix = decode(ids[:i])
        if len(prefix) in (start, end) and text.startswith(prefix):
            bounds.setdefault(len(prefix), i)
        if len(prefix) > end:
            break
    if start not in bounds or end not in bounds:
        return None
    a, b = bounds[start], bounds[end]
    if set(ids[a:b]).intersection(tokenizer.all_special_ids) or decode(ids[a:b]).lower() != executed:
        return None
    return a, b


def feedback(tokenizer, text, command):
    lines = (text or "").strip().splitlines()
    if lines and lines[0].strip().lower() in {command, "> " + command}:
        lines.pop(0)
    body = "\n".join(
        line
        for line in lines
        if not re.fullmatch(
            r"\s*(?:reward|score|done|success)\s*[:=]\s*(?:true|false|[-+.0-9]+)\s*", line, re.I
        )
    ).strip()
    ids = tokenizer.encode(body, add_special_tokens=False) if body else []
    return (ids[:256] + ids[-256:], True) if len(ids) > 512 else (ids, False)


def read_states(hidden, mask, spans, packed=False, mean=False):
    """Capture the input of model.norm. FSDP must still run the entire policy forward."""
    a, b = spans.T
    positions = torch.arange(mask.shape[1], device=mask.device)
    chosen = (positions >= (a if mean else b - 1)[:, None]) & (positions < b[:, None])
    if (chosen & ~mask.bool()).any() or (a < 0).any() or (b <= a).any() or (b > mask.size(1)).any():
        raise ValueError("invalid action span")
    rows, cols = chosen.nonzero(as_tuple=True)
    if packed:
        if hidden.shape[:2] != (1, int(mask.sum())):
            raise ValueError("unsupported sequence sharding")
        selected = hidden[0, mask.long().flatten().cumsum(0)[rows * mask.size(1) + cols] - 1]
    else:
        selected = hidden[rows, cols]
    if not mean:
        return selected.float()
    return (
        selected.new_zeros(len(a), hidden.size(-1), dtype=torch.float32).index_add_(0, rows, selected.float())
        / (b - a)[:, None]
    )


def vector_head(d):
    return nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 512), nn.SiLU(), nn.Linear(512, d))


def vector_loss(head, states, targets, valid):
    pred = F.normalize(head(states.float()), eps=1e-6)
    return (1 - (pred * targets.detach()).sum(-1))[valid].sum()


def normalize_targets(v, valid, center=None, raw=False):
    v = v.detach().float()
    if center is None and not raw and valid.any():
        center = v[valid].mean(0)
    if not raw and center is not None:
        v = v - center
    valid = valid & (v.norm(dim=1) >= 1e-6) & v.isfinite().all(1)
    return F.normalize(v, eps=1e-6).masked_fill(~valid[:, None], 0), valid, center
