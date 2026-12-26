"""Single Ray driver, before actor dispatch. No group-local reductions on workers."""

import json
import math
import time
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence

from .alignment import feedback, normalize_targets, span
from .gain import Progress, Record


def rpc(group, ids, positions):
    from verl import DataProto
    from verl.protocol import pad_dataproto_to_divisor

    batch = DataProto.from_dict(
        tensors={
            "input_ids": pad_sequence(ids, batch_first=True),
            "attention_mask": pad_sequence([torch.ones_like(x) for x in ids], batch_first=True),
            "position_ids": pad_sequence(positions, batch_first=True),
        }
    )
    padded, _ = pad_dataproto_to_divisor(batch, group.world_size)
    return group.encode_prefix(padded).batch["features"][: len(ids)].float()


class Driver:
    def __init__(self, trainer):
        actor = trainer.config.actor_rollout_ref.actor
        self.mode = actor.get("prediction", "")
        self.gain = actor.get("gain_mode", "")
        self.seed = trainer.config.env.seed
        self.budget = actor.get("interaction_budget", 100000)
        if self.mode not in ("", "text", "vector", "mean", "raw") or self.gain not in (
            "",
            "gain",
            "perm",
            "self",
            "shadow",
        ):
            raise ValueError("unknown study arm")
        if self.budget <= 0:
            raise ValueError("interaction budget must be positive")
        self.weight = actor.get("prediction_weight", 0.1)
        self.progress = None
        self.center = None
        self.actions = 0
        self.crossed = False
        self.pending = []
        self.root = Path(trainer.config.trainer.default_local_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self.model = trainer.config.actor_rollout_ref.model.path
        if trainer.global_steps:
            path = (
                trainer.config.trainer.get("resume_from_path")
                or self.root / f"global_step_{trainer.global_steps}"
            )
            state = torch.load(Path(path) / "driver.pt", map_location="cpu", weights_only=False)
            if state["signature"] != self.signature():
                raise ValueError("checkpoint configuration mismatch")
            self.center, self.progress, self.actions = state["state"]

    def log_validation(self, trainer, metrics):
        if "val/success_rate" not in metrics:
            raise ValueError("missing ALFWorld validation success")
        row = dict(
            arm=trainer.config.trainer.experiment_name.rsplit("-", 1)[0],
            seed=self.seed,
            actions=self.actions,
            success=float(metrics["val/success_rate"]),
            step=trainer.global_steps,
        )
        with (self.root / "curve.jsonl").open("a" if self.actions else "w") as f:
            print(json.dumps(row), file=f)

    def signature(self):
        return self.mode, self.gain, self.seed, self.budget, self.weight, self.model

    def save(self, step):
        torch.save(
            dict(signature=self.signature(), state=(self.center, self.progress, self.actions)),
            self.root / f"global_step_{step}" / "driver.pt",
        )

    def prepare(self, trainer, batch, metrics):
        t, n = batch.batch, batch.non_tensor_batch
        size = len(set(zip(n["traj_uid"], n["step_id"])))
        self.crossed = (self.actions + size) * 10 // self.budget > self.actions * 10 // self.budget
        offset = t["input_ids"].shape[1] - t["responses"].shape[1]
        if not self.mode and not self.gain:
            self.actions += size
            metrics["latent/actions"] = self.actions
            return
        groups = defaultdict(dict)
        spans, bodies = [], []
        self.pending = []
        seen = set()
        skipped = truncated = 0
        trace = []
        for i, cmd in enumerate(n["executed_action"]):
            tid, step = n["traj_uid"][i], int(n["step_id"][i])
            key = tid, step
            mask = t["attention_mask"][i].bool()
            fallback = int(mask.long().argmax())
            spans.append((fallback, fallback + 1))
            bodies.append([])
            if key in seen:
                continue
            seen.add(key)
            group = groups[n["uid"][i]]
            reward = float(n["episode_rewards"][i])
            group.setdefault(tid, (reward, []))
            match = span(trainer.tokenizer, t["responses"][i].tolist(), cmd)
            if not match or not mask[offset + match[0] : offset + match[1]].all():
                skipped += 1
                continue
            a, b = spans[-1] = (offset + match[0], offset + match[1])
            bodies[-1], cut = feedback(trainer.tokenizer, n["next_obs"][i], cmd)
            truncated += cut
            if self.gain:
                info = n["training_record"][i]
                game = Path(info["game"])
                scene = game.parent.parent.name
                instance = scene + "/" + game.parent.name
                tokens = t["input_ids"][i, :b][mask[:b]].tolist()
                positions = t["position_ids"][i, :b][mask[:b]].tolist()
                prefix = " ".join(trainer.tokenizer.decode(tokens).lower().split())
                rec = Record(
                    instance,
                    scene.split("-")[0],
                    scene,
                    tid,
                    step,
                    cmd,
                    prefix,
                    tuple(tokens),
                    tuple(positions),
                    info["labels"],
                )
                group[tid][1].append(rec)
                self.pending.append(rec)
                trace.append(dict(key=key, span=[a, b], cmd=cmd, labels=rec.labels, instance=instance))
        metrics.update(
            {
                "latent/skipped": skipped,
                "latent/truncated": truncated,
                "latent/actions": self.actions + len(seen),
            }
        )
        if self.mode:
            batch.meta_info["prediction_weight"] = (
                self.weight * (1 + math.cos(math.pi * min(1, self.actions / self.budget))) / 2
            )
            t["action_span"] = torch.tensor(spans)
            lengths = torch.tensor(list(map(len, bodies)))
            valid = lengths > 0
            metrics["latent/feedback_tokens"] = int(lengths.sum())
            metrics["latent/empty"] = len(seen) - skipped - int(valid.sum())
            ids = [torch.tensor(x or [0]) for x in bodies]
            if self.mode == "text":
                t["feedback_ids"] = pad_sequence(ids, batch_first=True)
                t["feedback_len"] = lengths
            else:
                started = time.monotonic()
                v = rpc(trainer.ref_policy_wg, ids, [torch.arange(len(x)) for x in ids])
                metrics["latent/target_seconds"] = time.monotonic() - started
                target, valid, self.center = normalize_targets(v, valid, self.center, self.mode == "raw")
                t["feedback_target"] = target
            t["prediction_valid"] = valid
            metrics["latent/valid"] = int(valid.sum())
        if self.gain:
            if any(len(g) != trainer.config.env.rollout.n for g in groups.values()):
                raise ValueError("incomplete group")
            if self.progress is None:
                from transformers import AutoConfig

                self.progress = Progress(AutoConfig.from_pretrained(self.model).hidden_size, self.seed)

            def encode(records):
                features = rpc(
                    trainer.actor_rollout_wg,
                    [torch.tensor(r.tokens) for r in records],
                    [torch.tensor(r.positions) for r in records],
                )
                return {r.key: x for r, x in zip(records, features)}

            started = time.monotonic()
            extra, report = self.progress.run(groups, encode, self.gain)
            metrics["latent/gain_seconds"] = time.monotonic() - started
            metrics["latent/fit_size"] = len(self.progress.fit)
            metrics["latent/q_size"] = len(self.progress.q)
            metrics["latent/all_failed_rate"] = sum(
                not any(v[0] for v in g.values()) for g in groups.values()
            ) / len(groups)
            metrics["latent/q_rate"] = sum(
                isinstance(row, dict) and "details" in row for row in report.values()
            ) / len(groups)
            metrics["latent/nonzero_group_rate"] = sum(
                any(extra.get(tid, 0.0) for tid in g) for g in groups.values()
            ) / len(groups)
            metrics["latent/scored"] = sum(
                sum(v is not None for v in row.get("details", {}).values())
                for row in report.values()
                if isinstance(row, dict)
            )
            delta = t["advantages"].new_tensor([extra.get(k, 0.0) for k in n["traj_uid"]])
            t["advantages"] = t["advantages"] + delta[:, None] * t["response_mask"]
            metrics["latent/bonus_max"] = float(delta.abs().max())
            metrics["latent/scale"] = self.progress.scale or 0.0
            with (self.root / f"gain-{trainer.global_steps}.json").open("w") as f:
                json.dump(dict(groups=report, records=trace), f, allow_nan=False)
            n.pop("training_record")
        self.actions += len(seen)

    def commit(self):
        if self.progress:
            self.progress.commit(self.pending)
        self.pending = []
