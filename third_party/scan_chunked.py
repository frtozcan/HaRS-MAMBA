"""Chunked pure-PyTorch selective scan with the same interface and the same arithmetic as mamba_ssm's
selective_scan_ref (state-spaces/mamba v1.2.0, Apache-2.0); real A only.

The sequence is split into chunks of T tokens.  Inside every chunk (all chunks at once) the recurrence
h_t = exp(delta_t A) h_{t-1} + delta_t B_t u_t is evaluated in closed form from a zero state,
h_t = sum_{s<=t} exp(S_t - S_s) delta_s B_s u_s with S = cumsum(delta A), using a masked (T x T) segment sum so
that only differences of cumulative sums are exponentiated (no overflow).  The chunk-initial states are then
carried across chunks by a short loop over the number of chunks, and added as exp(S_t) h_0.  The result equals
selective_scan_ref up to float32 rounding (check_scan.py) while avoiding a Python loop over every token.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from einops import rearrange, repeat

CHUNK = 16


def selective_scan_chunked(u, delta, A, B, C, D=None, z=None, delta_bias=None, delta_softplus=False,
                           return_last_state=False, chunk=None):
    assert not A.is_complex(), "complex A not supported"
    T = chunk or CHUNK
    dtype_in = u.dtype
    u, delta, A = u.float(), delta.float(), A.float()
    if delta_bias is not None:
        delta = delta + delta_bias[..., None].float()
    if delta_softplus:
        delta = F.softplus(delta)
    b, d, L = u.shape
    n = A.shape[1]

    def as_bdln(M):                                  # -> (b, d or 1, L, n)
        M = M.float()
        if M.dim() == 2:                             # (d, n): constant over time
            return M[None, :, None, :].expand(b, d, L, n)
        if M.dim() == 3:                             # (b, n, L)
            return M.transpose(1, 2)[:, None]
        return repeat(M, "b g n l -> b (g h) l n", h=d // M.shape[1])

    Bm, Cm = as_bdln(B), as_bdln(C)
    pad = (-L) % T
    if pad:                                          # padded steps: delta = 0, u = 0 -> state unchanged
        delta, uu = F.pad(delta, (0, pad)), F.pad(u, (0, pad))
        Bm, Cm = F.pad(Bm, (0, 0, 0, pad)), F.pad(Cm, (0, 0, 0, pad))
    else:
        uu = u
    nc = (L + pad) // T
    dl = delta.reshape(b, d, nc, T)
    cum = torch.cumsum(dl[..., None] * A[None, :, None, None, :], dim=3)                 # b d c T n
    dBu = (dl * uu.reshape(b, d, nc, T))[..., None] * Bm.reshape(Bm.shape[0], Bm.shape[1], nc, T, n)
    seg = cum[..., :, None, :] - cum[..., None, :, :]                                     # b d c T(t) T(s) n
    mask = torch.ones(T, T, dtype=torch.bool, device=u.device).tril()[:, :, None]
    h_in = torch.einsum("bdctsn,bdcsn->bdctn", torch.exp(seg.masked_fill(~mask, float("-inf"))), dBu)
    decay = torch.exp(cum[:, :, :, -1])                                                   # b d c n
    starts, h = [], u.new_zeros(b, d, n)
    for c in range(nc):                                                                   # carry states across chunks
        starts.append(h)
        h = decay[:, :, c] * h + h_in[:, :, c, -1]
    h0 = torch.stack(starts, dim=2)                                                       # b d c n
    hs = h_in + torch.exp(cum) * h0[:, :, :, None, :]
    y = torch.einsum("bdctn,bdctn->bdct", hs, Cm.reshape(Cm.shape[0], Cm.shape[1], nc, T, n).expand_as(hs))
    y = y.reshape(b, d, nc * T)[..., :L]
    out = y if D is None else y + u * rearrange(D.float(), "d -> d 1")
    if z is not None:
        out = out * F.silu(z.float())
    out = out.to(dtype=dtype_in)
    return out if not return_last_state else (out, h)
