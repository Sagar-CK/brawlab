"""Single-arena CPU inference using the entities present in one game tick."""
import torch
from torch import nn
from torch.nn import functional as F


class ReadoutBlock(nn.Module):
    """Only the two fighters and world token feed the final readout."""

    def __init__(self, block):
        super().__init__()
        self.block = block

    def forward(self, x, present):
        block = self.block
        batch, tokens, width = x.shape
        projected = block.qkv(block.norm1(x))
        q, k, v = projected.view(batch, tokens, 3, block.heads, width // block.heads).permute(2, 0, 3, 1, 4)
        h = F.scaled_dot_product_attention(q[:, :, :3], k, v, attn_mask=present[:, None, None, :])
        z = x[:, :3] + block.out(h.transpose(1, 2).reshape(batch, 3, width))
        return z + block.mlp(block.norm2(z))


class ActiveEntities(nn.Module):
    variant = "entity"

    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, batch):
        parts, masks = self.encoder.tokens(batch)
        x = torch.cat(parts, -2).flatten(0, 1)
        present = torch.cat(masks, -1).flatten(0, 1)
        # This serving path has a batch and sequence length of one. Keep both
        # fighter queries even during respawn, together with the world query.
        indices = torch.cat((torch.arange(3, device=x.device), torch.nonzero(present[0, 3:]).flatten() + 3))
        x = x.index_select(1, indices)
        present = present.index_select(1, indices)
        for block in self.encoder.blocks:
            x = block(x, present)
        return self.encoder.readout(x[:, :3].flatten(1))[:, None, :]


def install(cpu):
    original = cpu.load_cpu_policy

    def load(checkpoint, threads):
        model, *metadata = original(checkpoint, threads)
        if model.encoder.variant != "entity":
            raise ValueError("active entity inference requires an entity-attention checkpoint")
        model.encoder.blocks[-1] = ReadoutBlock(model.encoder.blocks[-1])
        model.encoder = ActiveEntities(model.encoder)
        return model.eval(), *metadata

    cpu.load_cpu_policy = load
