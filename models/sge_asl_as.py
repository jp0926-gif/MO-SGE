"""Model definition extracted from ``TFT_3hurdle_ASL_AS.py``.

Training loops, data paths, checkpoints, and site-specific configuration are intentionally excluded.
"""

from __future__ import annotations
import math

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


class GLU(nn.Module):

    def __init__(self, input_size):
        super().__init__()
        self.a = nn.Linear(input_size, input_size)
        self.sigmoid = nn.Sigmoid()
        self.b = nn.Linear(input_size, input_size)

    def forward(self, x):
        """
        Args:
            x (torch.tensor): tensor passing through the gate
        """
        gate = self.sigmoid(self.b(x))
        x = self.a(x)
        return torch.mul(gate, x)


class TemporalLayer(nn.Module):

    def __init__(self, module):
        super().__init__()
        self.module = module

    def forward(self, x):
        t, n = (x.size(0), x.size(1))
        x = x.reshape(t * n, -1)
        x = self.module(x)
        x = x.reshape(t, n, x.size(-1))
        return x


class GatedResidualNetwork(nn.Module):

    def __init__(self, input_size, hidden_size, output_size, dropout, context_size=None, is_temporal=True):
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.context_size = context_size
        self.hidden_size = hidden_size
        self.dropout = dropout
        self.is_temporal = is_temporal
        if self.is_temporal:
            if self.input_size != self.output_size:
                self.skip_layer = TemporalLayer(nn.Linear(self.input_size, self.output_size))
            if self.context_size != None:
                self.c = TemporalLayer(nn.Linear(self.context_size, self.hidden_size, bias=False))
            self.dense1 = TemporalLayer(nn.Linear(self.input_size, self.hidden_size))
            self.elu = nn.ELU()
            self.dense2 = TemporalLayer(nn.Linear(self.hidden_size, self.output_size))
            self.dropout = nn.Dropout(self.dropout)
            self.gate = TemporalLayer(GLU(self.output_size))
            self.layer_norm = TemporalLayer(nn.BatchNorm1d(self.output_size))
        else:
            if self.input_size != self.output_size:
                self.skip_layer = nn.Linear(self.input_size, self.output_size)
            if self.context_size != None:
                self.c = nn.Linear(self.context_size, self.hidden_size, bias=False)
            self.dense1 = nn.Linear(self.input_size, self.hidden_size)
            self.elu = nn.ELU()
            self.dense2 = nn.Linear(self.hidden_size, self.output_size)
            self.dropout = nn.Dropout(self.dropout)
            self.gate = GLU(self.output_size)
            self.layer_norm = nn.BatchNorm1d(self.output_size)

    def forward(self, x, c=None):
        if self.input_size != self.output_size:
            a = self.skip_layer(x)
        else:
            a = x
        x = self.dense1(x)
        if c != None:
            c = self.c(c.unsqueeze(1))
            x += c
        eta_2 = self.elu(x)
        eta_1 = self.dense2(eta_2)
        eta_1 = self.dropout(eta_1)
        gate = self.gate(eta_1)
        gate += a
        if gate.size(0) > 1:
            x = self.layer_norm(gate)
        else:
            x = gate
        return x


class VariableSelectionNetwork(nn.Module):

    def __init__(self, input_size, output_size, hidden_size, dropout, context_size=None, is_temporal=True):
        super().__init__()
        self.hidden_size = hidden_size
        self.input_size = input_size
        self.output_size = output_size
        self.dropout = dropout
        self.context_size = context_size
        self.is_temporal = is_temporal
        self.flattened_inputs = GatedResidualNetwork(self.output_size * self.input_size, self.hidden_size, self.output_size, self.dropout, self.context_size, self.is_temporal)
        self.transformed_inputs = nn.ModuleList([GatedResidualNetwork(self.input_size, self.hidden_size, self.hidden_size, self.dropout, self.context_size, self.is_temporal) for i in range(self.output_size)])
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, embedding, context=None):
        sparse_weights = self.flattened_inputs(embedding, context)
        if self.is_temporal:
            sparse_weights = self.softmax(sparse_weights).unsqueeze(2)
        else:
            sparse_weights = self.softmax(sparse_weights).unsqueeze(1)
        transformed_embeddings = torch.stack([self.transformed_inputs[i](embedding[Ellipsis, i * self.input_size:(i + 1) * self.input_size]) for i in range(self.output_size)], axis=-1)
        combined = transformed_embeddings * sparse_weights
        combined = combined.sum(axis=-1)
        return (combined, sparse_weights)


class ScaledDotProductAttention(nn.Module):

    def __init__(self, dropout=0.0):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.softmax = nn.Softmax(dim=2)

    def forward(self, query, key, value, mask=None):
        d_k = query.size(-1)
        scores = torch.matmul(query, key.transpose(1, 2)) / math.sqrt(d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1000000000.0)
        attn = self.softmax(scores)
        attn = self.dropout(attn)
        out = torch.matmul(attn, value)
        return (out, attn)


class InterpretableMultiHeadAttention(nn.Module):

    def __init__(self, num_attention_heads, hidden_size, dropout=0.0):
        super().__init__()
        assert hidden_size % num_attention_heads == 0, 'hidden_size must be divisible by num_attention_heads'
        self.num_attention_heads = num_attention_heads
        self.hidden_size = hidden_size
        self.head_dim = hidden_size // num_attention_heads
        self.dropout = nn.Dropout(dropout)
        self.qs = nn.ModuleList([nn.Linear(self.hidden_size, self.head_dim, bias=False) for _ in range(self.num_attention_heads)])
        self.ks = nn.ModuleList([nn.Linear(self.hidden_size, self.head_dim, bias=False) for _ in range(self.num_attention_heads)])
        self.v = nn.Linear(hidden_size, hidden_size, bias=False)
        self.attention = ScaledDotProductAttention(dropout=dropout)
        self.out_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)

    def forward(self, query, key, value, mask=None):
        """
        query,key,value: (B, T, hidden_size)
        mask: (B*H, T, T) with 1/0 (keep/mask)
        """
        B, T, _ = query.shape
        H, D = (self.num_attention_heads, self.head_dim)
        v_shared = self.v(value)
        v_by_head = v_shared.view(B, T, H, D).permute(0, 2, 1, 3)
        heads_out, heads_attn = ([], [])
        for h in range(H):
            q_h = self.qs[h](query)
            k_h = self.ks[h](key)
            v_h = v_by_head[:, h, :, :]
            mask_h = None if mask is None else mask[h * B:(h + 1) * B]
            out_h, attn_h = self.attention(q_h, k_h, v_h, mask_h)
            heads_out.append(out_h)
            heads_attn.append(attn_h)
        out = torch.stack(heads_out, dim=0).mean(dim=0)
        out = out.repeat(1, 1, H)
        out = self.out_proj(out)
        out = self.dropout(out)
        attn = torch.stack(heads_attn, dim=0).mean(dim=0)
        return (out, attn)


class QuantileLoss(nn.Module):

    def __init__(self, quantiles):
        super().__init__()
        self.quantiles = quantiles

    def forward(self, preds, target):
        assert not target.requires_grad
        assert preds.size(0) == target.size(0)
        losses = []
        for i, q in enumerate(self.quantiles):
            errors = target - preds[:, :, i]
            losses.append(torch.max((q - 1) * errors, q * errors).unsqueeze(1))
        loss = torch.mean(torch.sum(torch.cat(losses, dim=2), dim=2))
        return loss


class TFT(nn.Module):

    def __init__(self, quantiles, dropout, device, hidden_layer_size, num_lstm_layers, embedding_dim, encoder_steps, num_attention_heads, col_to_idx, static_covariates, time_dependent_categorical, time_dependent_continuous, category_counts, known_time_dependent, observed_time_dependent):
        super().__init__()
        self.col_to_idx = col_to_idx
        self.static_covariates = static_covariates
        self.time_dependent_categorical = time_dependent_categorical
        self.time_dependent_continuous = time_dependent_continuous
        self.category_counts = category_counts
        self.known_time_dependent = known_time_dependent
        self.observed_time_dependent = observed_time_dependent
        self.time_dependent = self.known_time_dependent + self.observed_time_dependent
        self.encoder_steps = encoder_steps
        self.hidden_size = hidden_layer_size
        self.num_lstm_layers = num_lstm_layers
        self.dropout = dropout
        self.embedding_dim = embedding_dim
        self.num_attention_heads = num_attention_heads
        self.quantiles = quantiles
        self.device = device
        self.static_embeddings = nn.ModuleDict({col: nn.Embedding(self.category_counts[col], self.embedding_dim).to(self.device) for col in self.static_covariates})
        self.static_variable_selection = VariableSelectionNetwork(self.embedding_dim, len(self.static_covariates), self.hidden_size, self.dropout, is_temporal=False)
        self.static_context_variable_selection = GatedResidualNetwork(self.hidden_size, self.hidden_size, self.hidden_size, self.dropout, is_temporal=False)
        self.static_context_enrichment = GatedResidualNetwork(self.hidden_size, self.hidden_size, self.hidden_size, self.dropout, is_temporal=False)
        self.static_context_state_h = GatedResidualNetwork(self.hidden_size, self.hidden_size, self.hidden_size, self.dropout, is_temporal=False)
        self.static_context_state_c = GatedResidualNetwork(self.hidden_size, self.hidden_size, self.hidden_size, self.dropout, is_temporal=False)
        self.temporal_cat_embeddings = nn.ModuleDict({col: TemporalLayer(nn.Embedding(self.category_counts[col], self.embedding_dim)).to(self.device) for col in self.time_dependent_categorical})
        self.temporal_real_transformations = nn.ModuleDict({col: TemporalLayer(nn.Linear(1, self.embedding_dim)).to(self.device) for col in self.time_dependent_continuous})
        self.past_variable_selection = VariableSelectionNetwork(self.embedding_dim, len(self.time_dependent), self.hidden_size, self.dropout, context_size=self.hidden_size)
        self.future_variable_selection = VariableSelectionNetwork(self.embedding_dim, len([col for col in self.time_dependent if col not in self.observed_time_dependent]), self.hidden_size, self.dropout, context_size=self.hidden_size)
        self.lstm_encoder = nn.LSTM(input_size=self.hidden_size, hidden_size=self.hidden_size, num_layers=self.num_lstm_layers, dropout=self.dropout)
        self.lstm_decoder = nn.LSTM(input_size=self.hidden_size, hidden_size=self.hidden_size, num_layers=self.num_lstm_layers, dropout=self.dropout)
        self.gated_skip_connection = TemporalLayer(GLU(self.hidden_size))
        self.add_norm = TemporalLayer(nn.BatchNorm1d(self.hidden_size))
        self.static_enrichment = GatedResidualNetwork(self.hidden_size, self.hidden_size, self.hidden_size, self.dropout, self.hidden_size)
        self.multihead_attn = InterpretableMultiHeadAttention(self.num_attention_heads, self.hidden_size)
        self.attention_gated_skip_connection = TemporalLayer(GLU(self.hidden_size))
        self.attention_add_norm = TemporalLayer(nn.BatchNorm1d(self.hidden_size))
        self.position_wise_feed_forward = GatedResidualNetwork(self.hidden_size, self.hidden_size, self.hidden_size, self.dropout)
        self.output_gated_skip_connection = TemporalLayer(GLU(self.hidden_size))
        self.output_add_norm = TemporalLayer(nn.BatchNorm1d(self.hidden_size))
        self.gate1_low = TemporalLayer(nn.Linear(self.hidden_size, 1))
        self.gate2_high = TemporalLayer(nn.Linear(self.hidden_size, 1))
        self.low_head = TemporalLayer(nn.Linear(self.hidden_size, len(self.quantiles)))
        self.mid_head = TemporalLayer(nn.Linear(self.hidden_size, len(self.quantiles)))
        self.high_head = TemporalLayer(nn.Linear(self.hidden_size, len(self.quantiles)))

    def define_static_covariate_encoders(self, x):
        embedding_vectors = [self.static_embeddings[col](x[:, 0, self.col_to_idx[col]].long().to(self.device)) for col in self.static_covariates]
        static_embedding = torch.cat(embedding_vectors, dim=1)
        static_encoder, static_weights = self.static_variable_selection(static_embedding)
        static_context_s = self.static_context_variable_selection(static_encoder)
        static_context_e = self.static_context_enrichment(static_encoder)
        static_context_h = self.static_context_state_h(static_encoder)
        static_context_c = self.static_context_state_c(static_encoder)
        return (static_encoder, static_weights, static_context_s, static_context_e, static_context_h, static_context_c)

    def define_past_inputs_encoder(self, x, context):
        if self.time_dependent_categorical:
            embedding_vectors = torch.cat([self.temporal_cat_embeddings[col](x[:, :, self.col_to_idx[col]].long().unsqueeze(-1)) for col in self.time_dependent_categorical], dim=2)
        else:
            embedding_vectors = torch.empty((x.size(0), x.size(1), 0), device=self.device)
        transformation_vectors = torch.cat([self.temporal_real_transformations[col](x[:, :, self.col_to_idx[col]]) for col in self.time_dependent_continuous], dim=2)
        past_inputs = torch.cat([embedding_vectors, transformation_vectors], dim=2)
        past_encoder, past_weights = self.past_variable_selection(past_inputs, context)
        return (past_encoder.transpose(0, 1), past_weights)

    def define_known_future_inputs_decoder(self, x, context):
        if self.time_dependent_categorical:
            embedding_vectors = torch.cat([self.temporal_cat_embeddings[col](x[:, :, self.col_to_idx[col]].long().unsqueeze(-1)) for col in self.time_dependent_categorical if col not in self.observed_time_dependent], dim=2)
        else:
            embedding_vectors = torch.empty((x.size(0), x.size(1), 0), device=self.device)
        transformation_vectors = torch.cat([self.temporal_real_transformations[col](x[:, :, self.col_to_idx[col]]) for col in self.time_dependent_continuous if col not in self.observed_time_dependent], dim=2)
        future_inputs = torch.cat([embedding_vectors, transformation_vectors], dim=2)
        future_decoder, future_weights = self.future_variable_selection(future_inputs, context)
        return (future_decoder.transpose(0, 1), future_weights)

    def define_lstm_encoder(self, x, static_context_h, static_context_c):
        output, (state_h, state_c) = self.lstm_encoder(x, (static_context_h.unsqueeze(0).repeat(self.num_lstm_layers, 1, 1), static_context_c.unsqueeze(0).repeat(self.num_lstm_layers, 1, 1)))
        return (output, state_h, state_c)

    def define_lstm_decoder(self, x, state_h, state_c):
        if state_h.dim() == 3:
            h0, c0 = (state_h, state_c)
        else:
            h0 = state_h.unsqueeze(0).repeat(self.num_lstm_layers, 1, 1)
            c0 = state_c.unsqueeze(0).repeat(self.num_lstm_layers, 1, 1)
        output, _ = self.lstm_decoder(x, (h0, c0))
        return output

    def get_mask(self, attention_inputs):
        B, T, _ = attention_inputs.shape
        causal = torch.tril(torch.ones(T, T, device=attention_inputs.device))
        mask = causal.unsqueeze(0).expand(B * self.num_attention_heads, -1, -1)
        return mask

    def forward(self, x):
        static_encoder, static_weights, static_context_s, static_context_e, static_context_h, static_context_c = self.define_static_covariate_encoders(x)
        past_encoder, past_weights = self.define_past_inputs_encoder(x[:, :self.encoder_steps, :].float().to(self.device), static_context_s)
        future_decoder, future_weights = self.define_known_future_inputs_decoder(x[:, self.encoder_steps:, :].float().to(self.device), static_context_s)
        encoder_output, state_h, state_c = self.define_lstm_encoder(past_encoder, static_context_h, static_context_c)
        decoder_output = self.define_lstm_decoder(future_decoder, state_h, state_c)
        variable_selection_outputs = torch.cat([past_encoder, future_decoder], dim=0)
        lstm_outputs = torch.cat([encoder_output, decoder_output], dim=0)
        gated_outputs = self.gated_skip_connection(lstm_outputs)
        temporal_feature_outputs = self.add_norm(variable_selection_outputs.add(gated_outputs))
        temporal_feature_outputs = temporal_feature_outputs.transpose(0, 1)
        static_enrichment_outputs = self.static_enrichment(temporal_feature_outputs, static_context_e)
        mask = self.get_mask(static_enrichment_outputs)
        multihead_outputs, multihead_attention = self.multihead_attn(static_enrichment_outputs, static_enrichment_outputs, static_enrichment_outputs, mask=mask)
        attention_gated_outputs = self.attention_gated_skip_connection(multihead_outputs)
        attention_outputs = self.attention_add_norm(attention_gated_outputs.add(static_enrichment_outputs))
        temporal_fusion_decoder_outputs = self.position_wise_feed_forward(attention_outputs)
        gate_outputs = self.output_gated_skip_connection(temporal_fusion_decoder_outputs)
        norm_outputs = self.output_add_norm(gate_outputs.add(temporal_feature_outputs))
        decoder_feats = norm_outputs[:, self.encoder_steps:, :]
        logit_low = self.gate1_low(decoder_feats)
        logit_high_cond = self.gate2_high(decoder_feats)
        y_low_q = self.low_head(decoder_feats)
        y_mid_q = self.mid_head(decoder_feats)
        y_high_q = self.high_head(decoder_feats)
        attention_weights = {'multihead_attention': multihead_attention, 'static_weights': static_weights[Ellipsis, 0], 'past_weights': past_weights[Ellipsis, 0, :], 'future_weights': future_weights[Ellipsis, 0, :]}
        return {'logit_low': logit_low, 'logit_high_cond': logit_high_cond, 'y_low_q': y_low_q, 'y_mid_q': y_mid_q, 'y_high_q': y_high_q, 'attn': attention_weights}


def asymmetric_loss_with_logits_ps(logits, targets, gamma_pos=0.0, gamma_neg=4.0, m=0.05, eps=1e-08, reduction='mean'):
    """
    ASL with probability shifting (paper-style)
    logits, targets: same shape
    targets in {0,1}
    """
    targets = targets.float()
    p = torch.sigmoid(logits).clamp(min=eps, max=1.0 - eps)
    loss_pos = targets * (1.0 - p) ** gamma_pos * -torch.log(p)
    p_m = torch.clamp(p - m, min=0.0, max=1.0 - eps)
    loss_neg = (1.0 - targets) * p_m ** gamma_neg * -torch.log(1.0 - p_m)
    loss = loss_pos + loss_neg
    if reduction == 'mean':
        return loss.mean()
    elif reduction == 'sum':
        return loss.sum()
    elif reduction == 'none':
        return loss
    else:
        raise ValueError(f'Unknown reduction: {reduction}')


def hurdle3_quantile_loss_soft(outputs, target_last_log, th1_log, th2_log, quantiles, alpha_low=1.0, alpha_mid=5.0, alpha_high=3.0, lambda_gate=1.0, detach_probs_in_reg=True, beta_reg_true=0.0, g1_gamma_pos=2.0, g1_gamma_neg=0.0, g1_m=0.0, g2_gamma_pos=0.0, g2_gamma_neg=4.0, g2_m=0.05):
    """
    3-stage: LOW / MID / HIGH
    gate1: p_low = P(low)
    gate2: p_high_cond = P(high | not-low)   ✅ high positive

    reg_p  : soft mixing weighted by predicted gate probabilities
    reg_true: mixing weighted by observed stage membership
    reg = (1-beta)*reg_p + beta*reg_true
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
    if detach_probs_in_reg:
        p_low_w, p_mid_w, p_high_w = (p_low.detach(), p_mid.detach(), p_high.detach())
    else:
        p_low_w, p_mid_w, p_high_w = (p_low, p_mid, p_high)
    reg_p = (alpha_low * p_low_w * L_low + alpha_mid * p_mid_w * L_mid + alpha_high * p_high_w * L_high).mean()
    reg_true = (alpha_low * z_low * L_low + alpha_mid * z_mid * L_mid + alpha_high * z_high * L_high).mean()
    reg = (1.0 - beta_reg_true) * reg_p + beta_reg_true * reg_true
    total = lambda_gate * (loss_gate1 + loss_gate2) + reg
    info = {'gate1': loss_gate1.detach(), 'gate2': loss_gate2.detach(), 'reg': reg.detach(), 'reg_p': reg_p.detach(), 'reg_true': reg_true.detach(), 'p_low_mean': p_low.mean().detach(), 'p_highc_mean': p_high_c.mean().detach()}
    return (total, info)


SGEASLAS = TFT

__all__ = ['GLU', 'TemporalLayer', 'GatedResidualNetwork', 'VariableSelectionNetwork', 'ScaledDotProductAttention', 'InterpretableMultiHeadAttention', 'QuantileLoss', 'TFT', 'asymmetric_loss_with_logits_ps', 'hurdle3_quantile_loss_soft', 'SGEASLAS']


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

