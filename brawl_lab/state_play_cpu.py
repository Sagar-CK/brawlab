"""Opt-in single-thread CPU bridge for evaluating frozen v6 checkpoints.

Reuse the original request protocol, feature packing, sampling and recording loop.
Only the serving process installs these adapters. Training and its pinned sources
do not import this module.
"""
from __future__ import annotations

from array import array
import struct

import numpy as np
import torch
from torch import nn

from . import state_play, state_v5, state_v6


class Tick(nn.Module):
    """Trace the original one-tick math, including dynamic ring slots and fill lengths."""

    def __init__(self, policy):
        super().__init__()
        self.encoder, self.blocks = policy.encoder, policy.blocks
        self.norm, self.head, self.chunk = policy.norm, policy.head, policy.chunk

    def forward(self, batch, cos, sin, kv, slots, fills):
        return self.temporal(self.encoder(batch), cos, sin, kv, slots, fills)

    def temporal(self, h, cos, sin, kv, slots, fills):
        for i, block in enumerate(self.blocks):
            h = block.step(h, cos, sin, kv[i], slots[i], fills[i])
        return self.head(self.norm(h))[:, 0].unflatten(-1, (self.chunk, state_v5.MASKS))


class CategoricalToken(nn.Module):
    """Build the same adjacent one-hot vectors with a single scatter."""
    def __init__(self, original):
        super().__init__()
        self.net = original.net
        self.ids = original.ids
        sizes = torch.tensor(original.cards, dtype=torch.long)
        self.code_width = sum(original.cards)
        self.register_buffer("offsets", sizes.cumsum(0) - sizes)
        self.register_buffer("upper", sizes - 1)

    def forward(self, floats, codes, ids=None):
        index = torch.minimum(codes.long().clamp_min(0), self.upper) + self.offsets
        hot = floats.new_zeros((*index.shape[:-1], self.code_width), dtype=torch.float32)
        hot.scatter_(-1, index, 1.)
        parts = [floats.float(), hot]
        if self.ids is not None:
            parts.append(self.ids(ids.long()).float())
        return self.net(torch.cat(parts, -1))


class PooledGroup(nn.Module):
    """Select an original encoder contribution. Tracing removes the unused tokens."""
    def __init__(self, encoder, group):
        super().__init__()
        self.encoder = encoder
        self.group = group

    def forward(self, batch):
        parts, masks = self.encoder.tokens(batch)
        if self.group == "items":
            return (parts[2] * masks[2][..., None]).sum(-2, keepdim=True)
        if self.group == "powers":
            shape = (2, state_v6.SLOTS[1])
            powers = parts[3].unflatten(-2, shape)
            present = masks[3].unflatten(-1, shape)
            return (powers * present[..., None]).sum(-2)
        # Platform positions and presence also determine which collision surfaces move.
        return torch.cat([(part * mask[..., None]).sum(-2, keepdim=True)
                          for part, mask in zip(parts[4:], masks[4:])], -2)


class PooledTick(Tick):
    def forward(self, batch, cos, sin, kv, slots, fills, items, powers, geometry):
        parts, masks = self.encoder.tokens(batch)
        fighters = parts[0] * masks[0][..., None]
        groups = torch.cat([fighters, parts[1], items, powers, geometry], -2)
        h = self.encoder.readout(groups.flatten(-2))
        h = h + self.encoder.control_mlp(h)
        return self.temporal(h, cos, sin, kv, slots, fills)


def freeze(module, example):
    traced = torch.jit.trace(module.eval(), example, check_trace=False)
    return torch.jit.freeze(traced.eval(), optimize_numerics=False)


class CachedPooledTick(nn.Module):
    """Reuse only the most recent value of each group in a single CPU arena."""
    inputs = (("itf", "itc"), ("pwf", "pwc", "pwid"), ("static", "plf", "plc"))

    def __init__(self, policy, example):
        super().__init__()
        batch = example[0]
        self.groups = nn.ModuleList([freeze(PooledGroup(policy.encoder, group), (batch,))
                                     for group in ("items", "powers", "geometry")])
        self.remainder = freeze(PooledTick(policy), (*example, *(group(batch) for group in self.groups)))
        self.last_keys = [None] * len(self.groups)
        self.values = [None] * len(self.groups)

    def forward(self, batch, cos, sin, kv, slots, fills):
        for i, names in enumerate(self.inputs):
            # Snapshot bytes, including signed zero. A caller may update its tensors in place.
            arrays = [batch[name].numpy() for name in names]
            key = tuple((v.shape, v.dtype, v.tobytes()) for v in arrays)
            if key != self.last_keys[i]:
                self.values[i] = self.groups[i](batch)
                self.last_keys[i] = key
        return self.remainder(batch, cos, sin, kv, slots, fills, *self.values)


class CpuPolicy(state_v6.Policy):
    @torch.inference_mode()
    def step(self, batch, cache):
        t = cache["t"]
        # Compute positions with the original float64 formula. Keep one small block per match.
        i = t % 256
        if i == 0:
            positions = np.arange(t, t + 256)
            windows = torch.tensor(self.windows)
            ticks = torch.from_numpy(positions)[:, None]
            cache["rotation"] = state_v5.rope(positions, self.width // self.heads)
            cache["slots"] = ticks % windows
            cache["fills"] = torch.minimum(ticks + 1, windows)
        cos, sin = cache["rotation"]
        args = (batch, cos[i:i + 1], sin[i:i + 1], tuple(cache["kv"]), cache["slots"][i], cache["fills"][i])
        if getattr(self, "graph", None) is None:
            # Tracing mutates the supplied KV buffers. Use disposable buffers and run the real first tick once.
            probe = (*args[:3], tuple(self.new_cache()["kv"]), *args[4:])
            if self.encoder.variant == "pooled":
                self.graph = CachedPooledTick(self, probe)
            else:
                self.graph = freeze(Tick(self), probe)
        logits = self.graph(*args)
        cache["t"] += 1
        return logits


def load_cpu_policy(checkpoint, threads):
    if threads != 1:
        raise ValueError("fast v6 CPU evaluation requires --threads 1")
    torch.set_num_threads(1)
    ckpt = torch.load(checkpoint, mmap=True, map_location="cpu", weights_only=True)
    if ckpt.get("format") != "v6":
        raise ValueError("fast CPU evaluation requires a v6 checkpoint")
    with torch.device("meta"):
        model = CpuPolicy(ckpt["vocab"], ckpt["assets"], **ckpt["config"])
    model.load_state_dict(ckpt["model"], assign=True)
    for name in ("fighter", "items", "powers", "platforms", "surfaces", "world"):
        setattr(model.encoder, name, CategoricalToken(getattr(model.encoder, name)))
    model.input_precision = state_v6.check_input_precision(ckpt.get("input_precision", state_v6.INPUT_PRECISION))
    return model.eval(), ckpt["vocab"], model.history, ckpt.get("step"), 1.0, "v6", None


class TopFive:
    """Keep the original N-by-5 NumPy sidecar without a Python list per tick."""

    def __init__(self, typecode):
        self.values = array(typecode)

    def append(self, row):
        self.values.extend(row)

    def __array__(self, dtype=None, copy=None):
        values = np.asarray(self.values, dtype=dtype).reshape(-1, 5)
        return values.copy() if copy else values


class CpuPlayer(state_play.PlayerV5):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.log.update(t=array("q"), mask=array("q"), ms=array("d"), entropy=array("d"), p_current=array("d"),
                        top_masks=TopFive("q"), top_probs=TopFive("d"))


def fresh_requests(decode):
    """Only skip duplicates after the entire request, including its closing sequence number, validated."""
    last_seq = None

    def read(blob):
        nonlocal last_seq
        if len(blob) < 8 or struct.unpack_from("<i", blob, 4)[0] == last_seq:
            return None
        request = decode(blob)
        if request is not None:
            last_seq = request["seq"]
        return request

    return read


def main():
    # Bind the evaluation backend in this executable only. Keep the versioned bridge
    # loop itself intact, including seed lookup, match boundaries, and sidecar metadata.
    state_play.load_model = load_cpu_policy
    state_play.PlayerV5 = CpuPlayer
    state_play.parse = fresh_requests(state_play.parse)
    state_play.main()


if __name__ == "__main__":
    main()
