"""Network v1: minute-level day encoder (1-D CNN) + pooling over a participant's days + multi-task heads.

Input per day: the uint8 minute cache (9, 1440) and the per-day channel NaN flags (19); see mhc_io.py.
featurise() turns this, on the GPU, into 30 float channels x 1440 minutes and a per-day context vector.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

SQRT_SCALE = [16.0, 11.0, 90.0, 16.0, 11.0, None, 2.0]
LOG_DIV = [4.0, 4.0, 1.0, 4.0, 4.0, None, 6.0]
N_IN = 30
N_CTX = 19 + 7 + 2 + 1


# Ablation switch for the record (never set for the deliverable): environment variable MHC_ABL, JSON, e.g.
# {"pool": 5} = inputs averaged over 5-minute blocks; {"drop": ["energy"]} = blank a channel group
# (groups: phone, watch_motion, hr, energy, sleep, workouts).
import os as _os, json as _json
ABL = _json.loads(_os.environ.get("MHC_ABL", "{}"))
_GROUPS = {"phone": (0, 1, 2), "watch_motion": (3, 4), "hr": (5,), "energy": (6,)}


def featurise(q, flags, dayidx):
    """q uint8 (N,9,1440); flags bool (N,19); dayidx float (N,) days since first day.
    Returns x (N,30,1440) float32, ctx (N,29) float32."""
    N = q.shape[0]
    if ABL.get("drop"):
        q = q.clone(); flags = flags.clone()
        for g in ABL["drop"]:
            if g in _GROUPS:
                for c in _GROUPS[g]:
                    q[:, c] = 0; flags[:, c] = True
            elif g == "sleep":
                q[:, 7] &= 252; flags[:, 7:9] = True
            elif g == "workouts":
                q[:, 7] &= 3; q[:, 8] = 0; flags[:, 9:19] = True
    qf = q[:, :7].float()
    feats = []
    for c in (0, 1, 2, 3, 4, 6):
        code = qf[:, c]
        feats.append(code / 64.0)                                   # sqrt domain (variance-stabilised)
        feats.append(torch.log1p((code / SQRT_SCALE[c]) ** 2) / LOG_DIV[c])   # log domain (ratios become differences)
    hrm = q[:, 5] > 0
    bpm = (qf[:, 5] - 1.0) / 1.25 + 25.0
    feats.append(torch.where(hrm, (bpm - 75.0) / 25.0, torch.zeros_like(bpm)))
    feats.append(hrm.float())
    for b in range(8):
        feats.append(((q[:, 7] >> b) & 1).float())
    for b in range(4):
        feats.append(((q[:, 8] >> b) & 1).float())
    t = torch.arange(1440, device=q.device, dtype=torch.float32) * (2 * math.pi / 1440)
    tod = torch.stack([torch.sin(t), torch.cos(t), torch.sin(2 * t), torch.cos(2 * t)], 0)   # (4,1440)
    x = torch.stack(feats, 1)
    if ABL.get("pool", 1) > 1:
        k = int(ABL["pool"])
        x = F.avg_pool1d(x, k).repeat_interleave(k, dim=2)
    x = torch.cat([x, tod[None].expand(N, -1, -1)], 1)
    allzero = (q[:, :7].amax(2) == 0).float()                         # channel empty for the day (device not worn)
    sleep_few = torch.stack([((q[:, 7] & 1) > 0).sum(1) < 180, ((q[:, 7] & 2) > 0).sum(1) < 180], 1).float()
    ctx = torch.cat([flags.float(), allzero, sleep_few, (torch.log1p(dayidx.float()) / 7.0)[:, None]], 1)
    return x, ctx


class Res(nn.Module):
    def __init__(self, d, k, drop=0.0):
        super().__init__()
        self.c1 = nn.Conv1d(d, d, k, padding=k // 2, bias=False); self.b1 = nn.BatchNorm1d(d)
        self.c2 = nn.Conv1d(d, d, k, padding=k // 2, bias=False); self.b2 = nn.BatchNorm1d(d)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        h = F.gelu(self.b1(self.c1(x)))
        h = self.b2(self.c2(self.drop(h)))
        return F.gelu(x + h)


class Down(nn.Module):
    def __init__(self, din, dout, s):
        super().__init__()
        self.c = nn.Conv1d(din, dout, s, stride=s, bias=False); self.b = nn.BatchNorm1d(dout)

    def forward(self, x):
        return F.gelu(self.b(self.c(x)))


class DayEncoder(nn.Module):
    """1440 minutes -> pointwise MLP (per-minute cross-channel features) -> conv stages at 1, 5, 20 and 60 minutes."""

    def __init__(self, d0=64, dims=(96, 128, 160), demb=256, drop=0.1, blocks=1, k0=7, prof=0, tod_bins=0):
        super().__init__()
        self.pw = nn.Sequential(nn.Conv1d(N_IN, d0, 1), nn.GELU(), nn.Conv1d(d0, d0, 1, bias=False), nn.BatchNorm1d(d0))
        self.ctx = nn.Linear(N_CTX, d0)
        self.s0 = nn.Sequential(*[Res(d0, k0, drop) for _ in range(blocks)]) if k0 > 0 else nn.Identity()
        self.d1 = Down(d0, dims[0], 5); self.s1 = nn.Sequential(*[Res(dims[0], 5, drop) for _ in range(blocks)])
        self.d2 = Down(dims[0], dims[1], 4); self.s2 = nn.Sequential(*[Res(dims[1], 5, drop) for _ in range(blocks)])
        self.d3 = Down(dims[1], dims[2], 3); self.s3 = nn.Sequential(*[Res(dims[2], 3, drop) for _ in range(blocks)])
        self.prof = nn.Conv1d(dims[2], prof, 1) if prof else None      # clock-time-resolved read-out of the hourly tokens
        self.tod_bins = tod_bins
        dcat = d0 + dims[0] + 2 * dims[2] + N_CTX + 24 * prof + d0 * tod_bins
        self.out = nn.Sequential(nn.Linear(dcat, demb), nn.GELU())
        self.demb = demb

    def forward(self, x, ctx):
        h0 = F.gelu(self.pw(x) + self.ctx(ctx)[:, :, None])
        g0 = h0.mean(2)                       # soft histograms of per-minute states
        h = self.s0(h0)
        h = self.s1(self.d1(h)); g1 = h.mean(2)
        h = self.s2(self.d2(h))
        h = self.s3(self.d3(h))               # (N, d, 24) hourly tokens
        parts = [g0, g1, h.mean(2), h.amax(2), ctx]
        if self.prof is not None:
            parts.append(self.prof(h).flatten(1))
        if self.tod_bins:
            parts.append(F.adaptive_avg_pool1d(h0, self.tod_bins).flatten(1))
        g = torch.cat(parts, 1)
        return self.out(g.float())


class DayEncoderT(nn.Module):
    """Hybrid day encoder: the same pointwise per-minute MLP, then non-overlapping patches of `patch` minutes as
    tokens (+ learned clock-time position, + one context token) through a small pre-norm transformer."""

    def __init__(self, d0=64, d=192, layers=4, heads=4, ff=2, demb=256, drop=0.1, patch=10):
        super().__init__()
        self.pw = nn.Sequential(nn.Conv1d(N_IN, d0, 1), nn.GELU(), nn.Conv1d(d0, d0, 1, bias=False), nn.BatchNorm1d(d0))
        self.ctx = nn.Linear(N_CTX, d0)
        self.patch = nn.Conv1d(d0, d, patch, stride=patch)
        self.pos = nn.Parameter(torch.zeros(1, 1440 // patch, d)); nn.init.normal_(self.pos, std=0.02)
        self.ctx_tok = nn.Linear(N_CTX, d)
        layer = nn.TransformerEncoderLayer(d, heads, ff * d, dropout=drop, batch_first=True, norm_first=True, activation="gelu")
        self.tr = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.out = nn.Sequential(nn.Linear(d0 + 3 * d + N_CTX, demb), nn.GELU())
        self.demb = demb

    def forward(self, x, ctx):
        h0 = F.gelu(self.pw(x) + self.ctx(ctx)[:, :, None])
        g0 = h0.mean(2)
        t = self.patch(h0).transpose(1, 2) + self.pos
        t = torch.cat([self.ctx_tok(ctx)[:, None, :].to(t.dtype), t], 1)
        t = self.norm(self.tr(t))
        g = torch.cat([g0, t[:, 0], t[:, 1:].mean(1), t[:, 1:].amax(1), ctx], 1)
        return self.out(g.float())


def make_encoder(enc_kw=None):
    kw = dict(enc_kw or {})
    arch = kw.pop("arch", "cnn")
    return DayEncoderT(**kw) if arch == "T" else DayEncoder(**kw)


class PersonNet(nn.Module):
    """Encodes each day, pools days (masked mean, optionally + std), adds log(n_days), predicts all items."""

    def __init__(self, n_out, enc_kw=None, dh=256, drop=0.3, use_std=True):
        super().__init__()
        self.enc = make_encoder(enc_kw)
        d = self.enc.demb
        self.use_std = use_std
        din = d * (2 if use_std else 1) + 2
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(din, dh), nn.GELU(), nn.Dropout(drop), nn.Linear(dh, n_out))

    def pool_from_sums(self, s1, s2, cnt, ndays):
        """s1, s2 (P,d): sums of day embeddings and of their squares; cnt (P,) days used; ndays (P,) total days."""
        c = cnt.clamp(min=1)[:, None]
        mu = s1 / c
        parts = [mu]
        if self.use_std:
            var = (s2 / c - mu * mu).clamp(min=0)
            parts.append(torch.sqrt(var + 1e-4) * (cnt > 1).float()[:, None])
        ln = torch.log(ndays.float())
        parts.append(torch.stack([ln / 7.0, (ndays == 1).float()], 1))
        return torch.cat(parts, 1)

    def embed_days(self, q, flags, dayidx):
        x, ctx = featurise(q, flags, dayidx)
        return self.enc(x, ctx)

    def forward(self, q, flags, dayidx, slot, n_people, ndays):
        """slot (N,) long: which participant of the batch each day belongs to."""
        e = self.embed_days(q, flags, dayidx).float()
        s1 = torch.zeros(n_people, e.shape[1], device=e.device).index_add_(0, slot, e)
        s2 = torch.zeros(n_people, e.shape[1], device=e.device).index_add_(0, slot, e * e)
        cnt = torch.zeros(n_people, device=e.device).index_add_(0, slot, torch.ones(len(slot), device=e.device))
        z = self.pool_from_sums(s1, s2, cnt, ndays)
        return self.head(z), z

    # ---- streaming prediction over a whole split (used by predict.py) ----
    def new_acc(self, n_people, dev):
        d = self.enc.demb
        return [torch.zeros(n_people, d, device=dev), torch.zeros(n_people, d, device=dev), torch.zeros(n_people, device=dev)]

    def accumulate(self, acc, q, flags, dayidx, slot):
        e = self.embed_days(q, flags, dayidx).float()
        acc[0].index_add_(0, slot, e); acc[1].index_add_(0, slot, e * e)
        acc[2].index_add_(0, slot, torch.ones(len(slot), device=e.device))

    def accumulate_feat(self, acc, x, ctx, slot):
        """Same as accumulate, but with the featurised input (shared by all networks of an ensemble)."""
        e = self.enc(x, ctx).float()
        acc[0].index_add_(0, slot, e); acc[1].index_add_(0, slot, e * e)
        acc[2].index_add_(0, slot, torch.ones(len(slot), device=e.device))

    def scores_from_acc(self, acc, ndays, tasks):
        out = self.head(self.pool_from_sums(acc[0], acc[1], acc[2], ndays)).float()
        cols = []
        for t in tasks:
            o = out[:, t["off"]:t["off"] + t["n_out"]]
            if t["type"] == "ordinal":
                cols.append((torch.softmax(o, 1) * torch.arange(t["n_out"], device=o.device)).sum(1))
            else:
                cols.append(o[:, 0])
        return torch.stack(cols, 1)


def build(kind, kwargs):
    if kind == "PersonNet":
        return PersonNet(**kwargs)
    raise ValueError(kind)
