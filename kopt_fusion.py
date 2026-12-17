"""Optimized K=4 Comprehensive Functional Vector Fusion Network.

Key architectural improvements over v1 and naive K4:
  1. AdaptiveKFunc: Per-dimension non-diluted 4-way softmax gates + full 3xK cross-assay prior context
     (enabling PRISM <-> CTRP <-> HMS empirical history transfer with exact zero-history fallback).
  2. Trunk gradient decoupling (0.25 * h + 0.75 * h.detach() into Adaptive; zero mean-shrinking distillation
     on functional tail) so the pure pre-medication Student retains sharp tail potency.
  3. TeacherOpt: Amplitude-preserving multi-assay functional latent space (with cross-assay leave-one-platform-out
     prediction on overlapping CTRP/PRISM/HMS curves), zero-parameter tight-gap log-dose interpolation
     (1 / (1 + (gap / 0.35)^2)), and causal asymmetric Student alignment (filtering 24h expression through
     cross_e2f survival projection so sub-lethal transcriptional noise never corrupts functional heads).
"""
import torch
from torch import nn
import torch.nn.functional as F
from fusion import Student, block, mlp
from src.kconfig import K_FUNC

DIM_TO_ASSAY = (0, 1, 2, 2)


def masked_mse(pred: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    err = torch.where(mask.bool(), pred.float() - y.float(), 0.0)
    return err.square().sum() / mask.sum().clamp_min(1.0)


class AdaptiveExpr(nn.Module):
    """Expression adaptive residual with gentle trunk gradient isolation (exact fallback when no donors)."""

    def __init__(self, hidden: int = 128, width: int = 978):
        super().__init__()
        self.gate = nn.Sequential(block(hidden + 12 + 6, 64), nn.Linear(64, 5))
        self.code = nn.Sequential(nn.Linear(width, 48), nn.Tanh())
        self.res = nn.Sequential(block(hidden + 48 + 12, 64), nn.Linear(64, width))
        nn.init.zeros_(self.res[-1].bias)
        nn.init.normal_(self.res[-1].weight, std=0.001)

    def forward(self, h: torch.Tensor, y: torch.Tensor, meta: torch.Tensor, b0: torch.Tensor, b1: torch.Tensor, b2: torch.Tensor):
        ha = 0.25 * h + 0.75 * h.detach()
        pri = (b0, b1, b2)
        yd = y.detach()
        stats = torch.cat(
            [z.square().mean(1, keepdim=True).add(1e-6).sqrt() for z in pri]
            + [(z * yd).mean(1, keepdim=True) for z in pri],
            dim=1,
        )
        logits = self.gate(torch.cat([ha, meta, stats], dim=1)).float()
        ok = torch.cat([meta[:, 1:2], meta[:, 7:8], meta[:, 10:11]], dim=1)
        weights = torch.cat([logits[:, :3] - (1.0 - ok) * 1e4, logits[:, 3:4]], dim=1).softmax(dim=1)
        prior = sum(weights[:, k : k + 1] * p for k, p in enumerate(pri))
        z = self.code(prior)
        delta = self.res(torch.cat([ha, z, meta], dim=1))
        has = ok.amax(1, keepdim=True)
        adjust = prior + (weights[:, 3:4] - 1.0) * y * (2.0 * logits[:, 4:].sigmoid()) + has * delta
        return y + adjust, weights


class AdaptiveKFunc(nn.Module):
    """Multi-assay K=4 functional vector adaptive residual with cross-assay empirical transfer."""

    def __init__(self, hidden: int = 64, k_func: int = K_FUNC):
        super().__init__()
        self.k_func = k_func
        self.dim_emb = nn.Parameter(torch.randn(k_func, 8) * 0.02)
        self.cross_code = nn.Sequential(nn.Linear(6 * k_func, 48, bias=False), nn.Tanh())
        self.gate = nn.Sequential(
            nn.Linear(hidden + 12 + 6 + 48 + 8, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, 5),
        )
        self.res = nn.Sequential(block(hidden + 48 + 36, 64), nn.Linear(64, k_func))
        nn.init.zeros_(self.res[-1].bias)
        nn.init.normal_(self.res[-1].weight, std=0.001)

    def forward(
        self,
        h: torch.Tensor,
        y: torch.Tensor,
        meta3: torch.Tensor,
        b0: torch.Tensor,
        b1: torch.Tensor,
        b2: torch.Tensor,
    ):
        n = h.shape[0]
        ha = 0.25 * h + 0.75 * h.detach()
        meta4 = meta3[:, DIM_TO_ASSAY, :]  # [N, 4, 12]
        ok = torch.stack([meta4[:, :, 1], meta4[:, :, 7], meta4[:, :, 10]], dim=-1)  # [N, 4, 3]

        yd = y.detach()
        stats = torch.stack(
            [b0.abs(), b1.abs(), b2.abs(), b0 * yd, b1 * yd, b2 * yd],
            dim=-1,
        )  # [N, 4, 6] exact per-dimension non-diluted stats

        z_ctx = self.cross_code(torch.cat([b0, b1, b2, ok.reshape(n, 3 * self.k_func)], dim=1))  # [N, 48]
        g_in = torch.cat(
            [
                ha.unsqueeze(1).expand(-1, self.k_func, -1),
                meta4,
                stats,
                z_ctx.unsqueeze(1).expand(-1, self.k_func, -1),
                self.dim_emb.unsqueeze(0).expand(n, -1, -1),
            ],
            dim=-1,
        )
        logits = self.gate(g_in).float()  # [N, 4, 5]
        weights = torch.cat([logits[:, :, :3] - (1.0 - ok) * 1e4, logits[:, :, 3:4]], dim=-1).softmax(dim=-1)

        prior = weights[:, :, 0] * b0 + weights[:, :, 1] * b1 + weights[:, :, 2] * b2
        delta = self.res(torch.cat([ha, z_ctx, meta3.reshape(n, 36)], dim=1))
        has_any = ok.amax(dim=(1, 2)).unsqueeze(1)  # [N, 1]: exact 0 when all priors absent
        adjust = prior + (weights[:, :, 3] - 1.0) * y * (2.0 * logits[:, :, 4].sigmoid()) + has_any * delta
        return y + adjust, weights


class TeacherOpt(nn.Module):
    """Amplitude-preserving multi-assay functional & causal cross-endpoint JEPA teacher."""

    def __init__(self):
        super().__init__()
        self.enc_e = nn.Sequential(mlp(978, 32), nn.LayerNorm(32))
        self.dec_e = nn.Linear(32, 978)

        # Amplitude-preserving functional encoder (no unit-sphere LayerNorm!)
        self.enc_f = nn.Sequential(
            nn.Linear(2 * K_FUNC + 2, 64),
            nn.GELU(),
            nn.Linear(64, 32),
        )
        self.dec_f = nn.Sequential(
            nn.Linear(32 + 2, 64),
            nn.GELU(),
            nn.Linear(64, K_FUNC),
        )

        self.mix = mlp(3 * 32 + 3, 32)
        nn.init.zeros_(self.mix[-1].weight)
        nn.init.zeros_(self.mix[-1].bias)

        self.cross_f2e = mlp(32 + 2 + 128, 32)
        self.cross_e2f = mlp(32 + 2, 32)

        self.align_e2e = mlp(128, 32)
        self.align_e2f = mlp(128, 32)
        self.align_f2f = mlp(64, 32)
        self.hms_bias = nn.Parameter(torch.zeros(32))

    def encode_e(self, y_e: torch.Tensor) -> torch.Tensor:
        return self.enc_e(y_e)

    def encode_f_rows(self, t: dict, idx: torch.Tensor, active_mask: torch.Tensor) -> torch.Tensor:
        mask = t["mask"][idx] * active_mask
        obs = torch.where(mask.bool(), t["y"][idx], 0.0)
        dose = t["dose"][idx]
        return self.enc_f(torch.cat([obs, mask, dose], dim=-1))

    def interp_e(self, e: dict, idx: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        u, v = self.encode_e(e["y"][idx]).unbind(-2)
        r = pos[..., :1]
        return u + r * (v - u)

    def interp_f(self, t: dict, idx: torch.Tensor, pos: torch.Tensor, active_mask: torch.Tensor) -> torch.Tensor:
        u = self.encode_f_rows(t, idx[..., 0], active_mask)
        v = self.encode_f_rows(t, idx[..., 1], active_mask)
        r = pos[..., :1]
        return u + r * (v - u)

    def combine_f(self, grids: torch.Tensor, pos: torch.Tensor, available: torch.Tensor):
        # Tight interval reliability: 0.35 ≈ log10(2.2), strongly suppressing wide >10x bracket noise
        rel = available / (1.0 + (pos[..., 1] / 0.35).square())
        vals = grids * rel.unsqueeze(-1)
        rel_sum = rel.sum(1, keepdim=True)
        mean = vals.sum(1) / rel_sum.clamp_min(1e-6)
        has = (rel_sum > 1e-6).float()
        fused = has * (mean + self.mix(torch.cat([vals.flatten(1), rel], dim=1)))
        return fused, rel

    @staticmethod
    def dist_e(pred: torch.Tensor, target: torch.Tensor, weight) -> torch.Tensor:
        d = 1.0 - F.cosine_similarity(pred.float(), target.detach().float(), dim=1)
        return (d * weight).mean()

    @staticmethod
    def dist_f(pred: torch.Tensor, target: torch.Tensor, weight) -> torch.Tensor:
        pf, tf = pred.float(), target.detach().float()
        amp = F.smooth_l1_loss(pf, tf, reduction="none").mean(1)
        cos = 1.0 - F.cosine_similarity(pf, tf, dim=1)
        return ((amp + 0.4 * cos) * weight).mean()

    def forward(self, data, he: torch.Tensor, hf: torch.Tensor, queries, active_assays: torch.Tensor, active_dims: torch.Tensor, use_hms: bool):
        z = data.z
        ext = data.ext
        e, t = data.t
        x, r, oe, of, pf, ph = queries

        eq = z["eq"][x]
        rev = z["frev"][r]
        fq = rev[:, 0]

        # 1. Cross-endpoint Expression <- Multi-Assay Functional Curve
        avail_ef = z["available"][x] * active_assays.unsqueeze(0)
        grids_ef = self.interp_f(t, z["knots"][x], z["pos"][x], active_dims)
        peer_f, rel_ef = self.combine_f(grids_ef, z["pos"][x], avail_ef)
        we = rel_ef.amax(1)

        ze = self.encode_e(e["y"][eq])
        dose_e = e["dose"][eq]
        he_eq = he[: len(x)]

        loss_f2e = self.dist_e(self.cross_f2e(torch.cat([peer_f, dose_e, he_eq.detach()], dim=1)), ze, we)
        loss_e2f = self.dist_f(self.cross_e2f(torch.cat([ze, dose_e], dim=1)), peer_f, we)
        stu_e = self.dist_f(self.align_e2f(he_eq), peer_f, we) + 0.5 * self.dist_e(self.align_e2e(he_eq), ze, we)

        # 2. Cross-endpoint Functional <- Expression Curve (filtered through survival projection!)
        peer_e = self.interp_e(e, rev[:, 1:], z["frp"][r])
        wf = (1.0 / (1.0 + (z["frp"][r, 1] / 0.35).square())) * active_assays[t["assay"][fq].long()]
        dose_f = t["dose"][fq]
        hf_fq = hf[: len(r)]

        avail_fe = ext["frev_avail"][r] * active_assays.unsqueeze(0)
        grids_fe = self.interp_f(t, ext["frev_knots"][r], ext["frev_pos"][r], active_dims)
        true_zf, rel_fe = self.combine_f(grids_fe, ext["frev_pos"][r], avail_fe)
        wf_self = (rel_fe.amax(1) > 0).float()

        surv_zf = self.cross_e2f(torch.cat([peer_e.detach(), dose_f], dim=1)).detach()
        stu_f = self.dist_f(self.align_f2f(hf_fq), true_zf, wf_self) + 0.5 * self.dist_f(self.align_f2f(hf_fq), surv_zf, wf)

        # 3. Autoencoding + own-curve interior dose reconstruction
        zf_direct = self.encode_f_rows(t, fq, active_dims)
        rec_e = F.mse_loss(self.dec_e(ze), e["y"][eq])
        rec_f = masked_mse(self.dec_f(torch.cat([zf_direct, dose_f], dim=1)), t["y"][fq], t["mask"][fq] * active_dims)

        e_ix = z["eown"][oe]
        hid_e = self.interp_e(e, e_ix[:, 1:], z["eop"][oe])
        rec_e = rec_e + 0.4 * F.mse_loss(self.dec_e(hid_e), e["y"][e_ix[:, 0]])

        f_ix = z["fown"][of]
        hid_f = self.interp_f(t, f_ix[:, 1:], z["fop"][of], active_dims)
        rec_f = rec_f + 0.4 * masked_mse(
            self.dec_f(torch.cat([hid_f, t["dose"][f_ix[:, 0]]], dim=1)),
            t["y"][f_ix[:, 0]],
            t["mask"][f_ix[:, 0]] * active_dims,
        )

        # 4. Cross-Assay Leave-One-Platform-Out Functional Alignment (CTRP <-> PRISM <-> HMS)
        cross_assay = rec_f.new_zeros(())
        if active_assays.sum() > 1.5:
            ff_row = ext["f2f_rows"][pf]
            own_a = t["assay"][ff_row].long()
            own_oh = F.one_hot(own_a, num_classes=3).float()
            avail_other = ext["f2f_avail"][pf] * active_assays.unsqueeze(0) * (1.0 - own_oh)
            grids_ff = self.interp_f(t, ext["f2f_knots"][pf], ext["f2f_pos"][pf], active_dims)
            peer_other, rel_other = self.combine_f(grids_ff, ext["f2f_pos"][pf], avail_other)
            w_other = rel_other.amax(1) * active_assays[own_a]
            zf_own = self.encode_f_rows(t, ff_row, active_dims)
            pred_y_own = self.dec_f(torch.cat([peer_other, t["dose"][ff_row]], dim=1))
            m_own = t["mask"][ff_row] * active_dims * (w_other > 0).float().unsqueeze(1)
            cross_assay = 0.5 * masked_mse(pred_y_own, t["y"][ff_row], m_own) + 0.5 * self.dist_f(peer_other, zf_own, w_other)

        reg = (
            F.relu(0.45 - torch.sqrt(ze.float().var(0) + 1e-4)).mean()
            + F.relu(0.35 - torch.sqrt(zf_direct.float().var(0) + 1e-4)).mean()
        )

        # 5. Direct HMS same-well 24h expression + 72h count/growth paired alignment
        paired_loss = rec_f.new_zeros(())
        if use_hms:
            h_row = z["hms_rows"][ph]
            eh = z["hms_expr"][ph]
            a_h = self.encode_e(eh) + self.hms_bias
            b_h = self.encode_f_rows(t, h_row, active_dims)
            d_h = t["dose"][h_row]
            he_h = he[len(x) :]
            hf_h = hf[len(r) :]
            p_cross = (
                self.dist_e(self.cross_f2e(torch.cat([b_h, d_h, he_h.detach()], dim=1)), a_h, 1.0)
                + self.dist_f(self.cross_e2f(torch.cat([a_h, d_h], dim=1)), b_h, 1.0)
                + self.dist_f(self.align_e2f(he_h), b_h, 1.0)
                + self.dist_f(self.align_f2f(hf_h), b_h, 1.0)
            )
            p_rec = F.mse_loss(self.dec_e(a_h), eh) + masked_mse(
                self.dec_f(torch.cat([b_h, d_h], dim=1)), t["y"][h_row], t["mask"][h_row] * active_dims
            )
            paired_loss = 0.15 * (0.06 * p_rec + 0.05 * p_cross)

        return (
            0.06 * (rec_e + rec_f + 0.5 * cross_assay)
            + 0.01 * reg
            + 0.05 * (loss_f2e + loss_e2f)
            + 0.045 * (stu_e + stu_f)
            + paired_loss
        )


class KOptFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.student = Student()
        self.student.output[1] = nn.Linear(64, K_FUNC)
        self.adapt = nn.ModuleList([AdaptiveExpr(128, 978), AdaptiveKFunc(64, K_FUNC)])
        self.teacher = TeacherOpt()
