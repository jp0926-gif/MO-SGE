"""Uniform routing variant of the existing SGE-ASL implementation."""
import torch
from .sge_asl_as import TFT as _SGEASL, asymmetric_loss_with_logits_ps


class UniformSGEASL(_SGEASL):
    """Retain gate and experts; average expert quantile predictions equally."""

    def forward(self, x):
        outputs = super().forward(x)
        outputs["y_quantiles"] = (
            outputs["y_low_q"] + outputs["y_mid_q"] + outputs["y_high_q"]
        ) / 3.0
        return outputs


def hurdle3_quantile_loss_soft(outputs, target_last_log, th1_log, th2_log, quantiles, alpha_low=1.0, alpha_mid=5.0, alpha_high=3.0, lambda_gate=1.0, detach_probs_in_reg=True, beta_reg_true=0.0, g1_gamma_pos=2.0, g1_gamma_neg=0.0, g1_m=0.0, g2_gamma_pos=0.0, g2_gamma_neg=4.0, g2_m=0.05):
    """SGE-ASL gate loss with equal expert regression weights.

    ASL and stage weights match the parent module. Use beta_reg_true=0
    for the reported formulation. detach_probs_in_reg is retained for
    API compatibility and has no effect on constant routing weights.
    """
    logit_low = outputs['logit_low'][:, -1:, :]
    logit_high_c = outputs['logit_high_cond'][:, -1:, :]
    yl = outputs['y_low_q'][:, -1:, :]
    ym = outputs['y_mid_q'][:, -1:, :]
    yh = outputs['y_high_q'][:, -1:, :]
    t = target_last_log.unsqueeze(1) if target_last_log.dim() == 1 else target_last_log
    z_low = (t <= th1_log).float().unsqueeze(-1)
    z_mid = ((t > th1_log) & (t <= th2_log)).float().unsqueeze(-1)
    z_high = 1.0 - z_low - z_mid
    loss_gate1 = asymmetric_loss_with_logits_ps(logit_low, z_low, gamma_pos=g1_gamma_pos, gamma_neg=g1_gamma_neg, m=g1_m, reduction='mean')
    not_low = 1.0 - z_low
    denom = (z_mid + z_high).clamp_min(1e-06)
    target_high_cond = z_high / denom
    l2 = asymmetric_loss_with_logits_ps(logit_high_c, target_high_cond, gamma_pos=g2_gamma_pos, gamma_neg=g2_gamma_neg, m=g2_m, reduction='none')
    loss_gate2 = (l2 * not_low).sum() / not_low.sum().clamp_min(1.0)

    def qloss(pred, tgt, qs):
        T = tgt.unsqueeze(-1).expand_as(pred)
        errs = []
        for i, q in enumerate(qs):
            e = T[..., i] - pred[..., i]
            errs.append(torch.max((q - 1) * e, q * e))
        return torch.stack(errs, dim=-1).mean(dim=(-1, -2), keepdim=True)
    L_low = qloss(yl, t, quantiles)
    L_mid = qloss(ym, t, quantiles)
    L_high = qloss(yh, t, quantiles)
    p_low = torch.sigmoid(logit_low)
    p_high_c = torch.sigmoid(logit_high_c)
    p_not_low = 1.0 - p_low
    p_high = p_not_low * p_high_c
    p_mid = p_not_low * (1.0 - p_high_c)
    # Gate supervision is retained, but regression routing is uniform.
    p_low_w = torch.full_like(L_low, 1.0 / 3.0)
    p_mid_w = torch.full_like(L_mid, 1.0 / 3.0)
    p_high_w = torch.full_like(L_high, 1.0 / 3.0)
    reg_p = (alpha_low * p_low_w * L_low + alpha_mid * p_mid_w * L_mid + alpha_high * p_high_w * L_high).mean()
    reg_true = (alpha_low * z_low * L_low + alpha_mid * z_mid * L_mid + alpha_high * z_high * L_high).mean()
    reg = (1.0 - beta_reg_true) * reg_p + beta_reg_true * reg_true
    total = lambda_gate * (loss_gate1 + loss_gate2) + reg
    info = {'gate1': loss_gate1.detach(), 'gate2': loss_gate2.detach(), 'reg': reg.detach(), 'reg_p': reg_p.detach(), 'reg_true': reg_true.detach(), 'p_low_mean': p_low.mean().detach(), 'p_highc_mean': p_high_c.mean().detach()}
    return (total, info)


TFT = UniformSGEASL
__all__ = ["UniformSGEASL", "TFT", "hurdle3_quantile_loss_soft"]


import math


class AdaptiveASL:
    """Maintain gate-2 gamma_neg during training.

    Pass gamma_neg to the existing loss as g2_gamma_neg. After each training
    optimizer step, call update with the same forward outputs and observed
    log10(1 + C) targets used for that step. Do not update during validation
    or inference. Inputs must already exclude imputed target samples.

    Initialize gamma_neg with the selected site value (2, 3, or 4).
    """

    def __init__(self, gamma_neg, adapt_lambda=0.01, delta_p_target=0.0,
                 gamma_neg_min=1.0, gamma_neg_max=6.0):
        self.gamma_neg = float(gamma_neg)
        self.adapt_lambda = float(adapt_lambda)
        self.delta_p_target = float(delta_p_target)
        self.gamma_neg_min = float(gamma_neg_min)
        self.gamma_neg_max = float(gamma_neg_max)

    @torch.no_grad()
    def update(self, outputs, target_last_log,
               th1_log=math.log10(1001.0), th2_log=math.log10(10001.0)):
        """Update after a training step; return the gap, or None if undefined.

        A batch must contain both observed mid-stage and high-stage samples.
        Low-stage samples do not contribute. Threshold inequalities match
        the supplied training code exactly.
        """
        p = torch.sigmoid(outputs["logit_high_cond"][:, -1:, :])
        t = (target_last_log.unsqueeze(1) if target_last_log.dim() == 1
             else target_last_log)
        z_low = (t <= th1_log).float().unsqueeze(-1)
        z_mid = ((t > th1_log) & (t <= th2_log)).float().unsqueeze(-1)
        z_high = 1.0 - z_low - z_mid
        valid_mask = (1.0 - z_low) > 0.5
        target_high_cond = z_high / (z_mid + z_high).clamp_min(1e-6)
        pos_mask = (target_high_cond > 0.5) & valid_mask
        neg_mask = (target_high_cond <= 0.5) & valid_mask
        if not (pos_mask.any() and neg_mask.any()):
            return None
        delta_p = float((p[pos_mask].mean()
                         - (1.0 - p[neg_mask]).mean()).detach().cpu())
        updated = self.gamma_neg + self.adapt_lambda * (
            self.delta_p_target - delta_p)
        self.gamma_neg = max(self.gamma_neg_min,
                             min(updated, self.gamma_neg_max))
        return delta_p

__all__.append("AdaptiveASL")

