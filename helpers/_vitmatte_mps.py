"""Optional bounded workspaces for ViTMatte's global VitDet attention."""

from functools import partial
from inspect import signature


def _attention(layer, original, chunk, hidden_state, output_attentions=False,
               *, max_scores=150_000_000):
    """Split independent heads and rows of queries. Every key remains visible."""
    import torch
    from transformers.models.vitdet.modeling_vitdet import get_rel_pos

    batch, height, width, channels = hidden_state.shape
    length = height * width
    if output_attentions or length < 1024:
        return original(hidden_state, output_attentions=output_attentions)
    heads = layer.num_heads
    q, k, v = (layer.qkv(hidden_state).view(batch, length, 3, heads, -1)
               .permute(2, 0, 3, 1, 4).reshape(3, batch * heads, length, -1).unbind(0))
    rel_h = get_rel_pos(height, height, layer.rel_pos_h)
    rel_w = get_rel_pos(width, width, layer.rel_pos_w)
    grid = q.reshape(batch * heads, height, width, -1)
    output = torch.empty_like(grid)
    for i in range(0, batch * heads, chunk):
        group = slice(i, i + chunk)
        # Bound each float32 score matrix to about 600 MB where a row fits.
        rows = max(1, max_scores // (len(grid[group]) * width * length))
        for top in range(0, height, rows):
            part = slice(top, top + rows)
            queries = grid[group, part]
            row_bias = torch.einsum("bhwc,hkc->bhwk", queries, rel_h[part])
            col_bias = torch.einsum("bhwc,wkc->bhwk", queries, rel_w)
            scores = (queries.flatten(1, 2) * layer.scale) @ k[group].transpose(-1, -2)
            spatial = scores.view(*queries.shape[:3], height, width)
            spatial.add_(row_bias.unsqueeze(-1)).add_(col_bias.unsqueeze(-2))
            values = scores.softmax(dim=-1) @ v[group]
            output[group, part] = values.reshape_as(queries)
            del scores, spatial
    merged = output.reshape(batch, heads, height, width, -1).permute(0, 2, 3, 1, 4)
    return (layer.proj(merged.reshape(batch, height, width, channels)),)


def enable(model, chunk):
    """Change this inference model only. Leave other Transformers users alone."""
    from transformers.models.vitdet.modeling_vitdet import VitDetAttention

    layers = [layer for layer in model.modules()
              if type(layer) is VitDetAttention and layer.use_relative_position_embeddings]
    if not layers or any(tuple(signature(layer.forward).parameters) !=
                         ("hidden_state", "output_attentions") for layer in layers):
        raise ValueError("Incompatible VitDet backbone. Unset ROTOISFUN_VITMATTE_HEADS_PER_CHUNK")
    for layer in layers:
        layer.forward = partial(_attention, layer, layer.forward, chunk)
