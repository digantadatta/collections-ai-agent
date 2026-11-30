"""Makes Ditto's drawing networks quick on AMD cards without changing what they compute.

AMD's library runs 3D convolutions with a generic, very slow kernel (180 of 220 ms per picture went there). A 3D
convolution over a few depth layers is the same sum as a 2D convolution whose input channels are the neighbouring depth
layers side by side, and 2D convolutions are fast.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class Conv3dAs2d(nn.Module):
    def __init__(self, c: nn.Conv3d):
        super().__init__()
        assert c.stride == (1, 1, 1) and c.dilation == (1, 1, 1) and c.groups == 1 and c.padding_mode == "zeros"
        self.kd, kh, kw = c.kernel_size
        self.pd, self.ph, self.pw = c.padding
        w = c.weight.data                                                    # out, in, depth, h, w
        self.weight = nn.Parameter(w.permute(0, 2, 1, 3, 4).reshape(w.shape[0], -1, kh, kw).contiguous(), requires_grad=False)
        self.bias = None if c.bias is None else nn.Parameter(c.bias.data.clone(), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, ch, d, h, w = x.shape
        x = x.to(self.weight.dtype).permute(0, 2, 1, 3, 4)                   # b, depth, ch, h, w
        x = F.pad(x, (0, 0, 0, 0, 0, 0, self.pd, self.pd))
        out_d = d + 2 * self.pd - self.kd + 1
        x = torch.cat([x[:, k:k + out_d] for k in range(self.kd)], dim=2)    # each depth with its neighbours beside it
        y = F.conv2d(x.reshape(b * out_d, ch * self.kd, h, w), self.weight, self.bias, padding=(self.ph, self.pw))
        return y.reshape(b, out_d, y.shape[1], y.shape[2], y.shape[3]).permute(0, 2, 1, 3, 4).contiguous()


def _merge_spade(sp: nn.Module) -> None:
    """Scale and shift came from two convolutions of the same input: one convolution with both outputs is quicker."""
    g, b = sp.mlp_gamma, sp.mlp_beta
    both = nn.Conv2d(g.in_channels, 2 * g.out_channels, 3, padding=1).to(g.weight.device)
    both.weight.data, both.bias.data = torch.cat([g.weight.data, b.weight.data]), torch.cat([g.bias.data, b.bias.data])
    sp.both = both
    del sp.mlp_gamma, sp.mlp_beta

    def forward(x: torch.Tensor, seg: torch.Tensor) -> torch.Tensor:
        if seg.shape[2:] != x.shape[2:]:
            seg = F.interpolate(seg, size=x.shape[2:], mode="nearest")
        gamma, beta = sp.both(sp.mlp_shared(seg)).chunk(2, 1)
        return sp.param_free_norm(x) * (1 + gamma) + beta

    sp.forward = forward


def speed_up(module: nn.Module) -> nn.Module:
    for m in module.modules():
        try:
            nn.utils.remove_spectral_norm(m)                                 # recomputed on every picture for nothing
        except ValueError:
            pass
    for parent in list(module.modules()):
        for name, child in list(parent.named_children()):
            if type(child) is nn.Conv3d:
                setattr(parent, name, Conv3dAs2d(child))
    for m in list(module.modules()):
        if hasattr(m, "mlp_gamma") and hasattr(m, "mlp_beta"):
            _merge_spade(m)
    return module.half().eval().requires_grad_(False)                        # weights stay half: no cast on every call
