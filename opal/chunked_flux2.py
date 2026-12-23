"""Lets FLUX.2 [klein] draw 4 MP pictures inside 8 GB. Its single-stream blocks compute one huge (tokens x 27,648) projection
and a (tokens x 12,288) join at once: ~1.4 GB at 4 MP. Everything but attention works token by token, so this does
those parts in slices of CHUNK tokens; the result is the same maths in a different order."""
import torch
from diffusers.models.transformers.transformer_flux2 import Flux2ParallelSelfAttnProcessor, apply_rotary_emb, dispatch_attention_fn

CHUNK = 4096


class ChunkedParallelSelfAttnProcessor(Flux2ParallelSelfAttnProcessor):
    def __call__(self, attn, hidden_states, attention_mask=None, image_rotary_emb=None):
        qkv_dim = 3 * attn.inner_dim
        qkv, mlp = [], []
        for x in hidden_states.split(CHUNK, dim=1):
            y = attn.to_qkv_mlp_proj(x)
            qkv.append(y[..., :qkv_dim])
            mlp.append(attn.mlp_act_fn(y[..., qkv_dim:]))
            del y
        query, key, value = torch.cat(qkv, dim=1).chunk(3, dim=-1)
        del qkv
        query = attn.norm_q(query.unflatten(-1, (-1, attn.head_dim)))
        key = attn.norm_k(key.unflatten(-1, (-1, attn.head_dim)))
        value = value.unflatten(-1, (-1, attn.head_dim))
        if image_rotary_emb is not None:
            query = apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)
            key = apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)
        a = dispatch_attention_fn(query, key, value, attn_mask=attention_mask, backend=self._attention_backend,
                                  parallel_config=self._parallel_config).flatten(2, 3).to(query.dtype)
        del query, key, value
        return torch.cat([attn.to_out(torch.cat([s, m], dim=-1)) for s, m in zip(a.split(CHUNK, dim=1), mlp)], dim=1)


def chunked(f):
    return lambda x, *a, **k: torch.cat([f(s, *a, **k) for s in x.split(CHUNK, dim=1)], dim=1)


def use(transformer):
    for b in transformer.single_transformer_blocks:
        b.attn.set_processor(ChunkedParallelSelfAttnProcessor())
    for b in transformer.transformer_blocks:                  # the double-stream blocks' feed-forwards (tokens x 18,432)
        b.ff.forward, b.ff_context.forward = chunked(b.ff.forward), chunked(b.ff_context.forward)
