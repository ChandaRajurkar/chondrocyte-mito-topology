"""
Pure-PyTorch (CPU) re-implementation of the Vision-Mamba trained on GPU.

mamba-ssm uses custom CUDA kernels (GPU-only). Here the Mamba block's
selective state-space scan is written in plain PyTorch so the GPU-trained
weights (output/deep_image_models/mamba_model.pt) load and run on CPU.
Parameter names/shapes match mamba_ssm.Mamba so the state_dict loads as-is.

Config (read from the checkpoint): d_model=192, d_state=16, d_conv=4,
expand=2 -> d_inner=384, dt_rank=12, depth=6.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class MambaCPU(nn.Module):
    """One Mamba block, CPU selective scan. Matches mamba_ssm.Mamba params."""
    def __init__(self, d_model=192, d_state=16, d_conv=4, expand=2, dt_rank=12):
        super().__init__()
        d_inner = expand * d_model
        self.d_inner, self.d_state, self.dt_rank = d_inner, d_state, dt_rank
        self.in_proj = nn.Linear(d_model, 2 * d_inner, bias=False)
        self.conv1d = nn.Conv1d(d_inner, d_inner, d_conv, groups=d_inner,
                                padding=d_conv - 1, bias=True)
        self.x_proj = nn.Linear(d_inner, dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(dt_rank, d_inner, bias=True)
        self.A_log = nn.Parameter(torch.zeros(d_inner, d_state))
        self.D = nn.Parameter(torch.zeros(d_inner))
        self.out_proj = nn.Linear(d_inner, d_model, bias=False)

    def forward(self, x):                       # x: (B, L, d_model)
        B, L, _ = x.shape
        xz = self.in_proj(x)                    # (B, L, 2*d_inner)
        xi, z = xz.chunk(2, dim=-1)             # each (B, L, d_inner)
        # causal depthwise conv + SiLU
        xc = self.conv1d(xi.transpose(1, 2))[..., :L].transpose(1, 2)
        xc = F.silu(xc)
        # input-dependent dt, B, C
        x_dbl = self.x_proj(xc)                 # (B, L, dt_rank+2*d_state)
        dt, Bp, Cp = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = F.softplus(self.dt_proj(dt))       # (B, L, d_inner)
        A = -torch.exp(self.A_log)              # (d_inner, d_state)
        # discretise
        dA = torch.exp(dt.unsqueeze(-1) * A)                    # (B,L,d_inner,d_state)
        dBu = dt.unsqueeze(-1) * Bp.unsqueeze(2) * xc.unsqueeze(-1)  # (B,L,d_inner,d_state)
        # sequential scan
        h = torch.zeros(B, self.d_inner, self.d_state, device=x.device, dtype=x.dtype)
        ys = []
        for t in range(L):
            h = dA[:, t] * h + dBu[:, t]
            ys.append((h * Cp[:, t].unsqueeze(1)).sum(-1))     # (B, d_inner)
        y = torch.stack(ys, dim=1)              # (B, L, d_inner)
        y = y + xc * self.D
        y = y * F.silu(z)
        return self.out_proj(y)


class VisionMambaCPU(nn.Module):
    """Matches train_mamba.VisionMamba (patch -> Mamba blocks -> pool -> head)."""
    def __init__(self, n_classes=5, img=112, patch=8, d_model=192, depth=6):
        super().__init__()
        self.patch = nn.Conv2d(3, d_model, patch, patch)
        n_tok = (img // patch) ** 2
        self.pos = nn.Parameter(torch.zeros(1, n_tok, d_model))
        self.blocks = nn.ModuleList([MambaCPU(d_model=d_model) for _ in range(depth)])
        self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(depth)])
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Dropout(0.2),
                                  nn.Linear(d_model, n_classes))

    def forward(self, x):
        x = self.patch(x).flatten(2).transpose(1, 2) + self.pos
        for blk, nm in zip(self.blocks, self.norms):
            x = x + blk(nm(x))
        return self.head(x.mean(1))


def load_cpu_mamba(ckpt_path, n_classes=5):
    ck = torch.load(ckpt_path, map_location="cpu")
    sd = ck["state_dict"] if "state_dict" in ck else ck
    depth = ck.get("depth", 6) if isinstance(ck, dict) else 6
    net = VisionMambaCPU(n_classes=n_classes, depth=depth)
    net.load_state_dict(sd)
    net.eval()
    return net
