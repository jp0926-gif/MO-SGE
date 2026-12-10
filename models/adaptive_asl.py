"""Gate-2 adaptive ASL controller extracted from TFT_3hurdle_ASL_AS.py."""
import math
import torch


class AdaptiveASL:
    """Maintain gate-2 gamma_neg for SGE-ASL and Uniform SGE-ASL.

    Pass gamma_neg to the existing loss as g2_gamma_neg. After each training
    optimizer step, call update with the same forward outputs and observed
    log10(1 + C) targets used for that step. Do not update during validation
    or inference. Inputs must already exclude imputed target samples.

    The source experiment initializes gamma_neg by site (2, 3, or 4).
    Its update rate is 0.01, target probability gap is 0, and bounds are 1-6.
    This controller changes only gate-2 gamma_neg; it does not replace ASL.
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
