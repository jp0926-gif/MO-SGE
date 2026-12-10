"""Model definition extracted from ``TFT_MTL_ASL.py``.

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
        self.cls_head = TemporalLayer(nn.Linear(self.hidden_size, 3))
        self.reg_head = TemporalLayer(nn.Linear(self.hidden_size, len(self.quantiles)))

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
        cls_logits = self.cls_head(decoder_feats)
        y_q = self.reg_head(decoder_feats)
        attention_weights = {'multihead_attention': multihead_attention, 'static_weights': static_weights[Ellipsis, 0], 'past_weights': past_weights[Ellipsis, 0, :], 'future_weights': future_weights[Ellipsis, 0, :]}
        return {'cls_logits': cls_logits, 'y_q': y_q, 'attn': attention_weights}


def make_class_weights_h7(yy_train, flags_train_seq, th1_log, th2_log, mode='sqrt_inv'):
    y = np.asarray(yy_train).reshape(-1)
    f = np.asarray(flags_train_seq).reshape(-1)
    mask = f == 0
    y_obs = y[mask]
    cls = np.zeros(len(y_obs), dtype=int)
    cls[(y_obs > th1_log) & (y_obs <= th2_log)] = 1
    cls[y_obs > th2_log] = 2
    counts = np.bincount(cls, minlength=3).astype(float)
    counts[counts == 0] = 1.0
    if mode == 'none':
        weights = np.ones_like(counts)
    elif mode == 'sqrt_inv':
        N = counts.sum()
        K = len(counts)
        weights = np.sqrt(N / (K * counts))
    else:
        raise ValueError(f'Unknown class weight mode: {mode}')
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def multiclass_asymmetric_loss_with_logits(logits, targets, class_weights=None, mode='base', gamma_pos=0.0, gamma_neg=4.0, clip=0.05, margin=0.05, eps=1e-08):
    """One-vs-rest ASL for a mutually exclusive three-class target.

    The MTL classification head and its operational argmax prediction remain
    unchanged. ASL is applied to the one-hot warning-stage target so this file
    isolates the loss-function effect without adding stage-guided experts or a
    learned gate.
    """
    targets_one_hot = F.one_hot(targets, num_classes=logits.shape[-1]).to(logits.dtype)
    p = torch.sigmoid(logits).clamp(min=eps, max=1.0 - eps)
    loss_pos = targets_one_hot * (1.0 - p) ** gamma_pos * -torch.log(p)
    if mode == 'base':
        p_neg = 1.0 - p
        if clip is not None and clip > 0:
            p_neg = (p_neg + clip).clamp(max=1.0)
        loss_neg = (1.0 - targets_one_hot) * p ** gamma_neg * -torch.log(p_neg.clamp_min(eps))
    elif mode in {'ps', 'adaptive'}:
        p_shifted = torch.clamp(p - margin, min=0.0, max=1.0 - eps)
        loss_neg = (1.0 - targets_one_hot) * p_shifted ** gamma_neg * -torch.log(1.0 - p_shifted)
    else:
        raise ValueError(f'Unknown ASL mode: {mode!r}')
    loss = loss_pos + loss_neg
    if class_weights is not None:
        weights = class_weights.to(device=logits.device, dtype=logits.dtype)
        loss = loss * weights.unsqueeze(0)
    return loss.sum(dim=-1).mean()


def mtl_reg_cls_loss(outputs, target_last_log, th1_log, th2_log, quantiles, lambda_cls=1.0, lambda_reg=1.0, class_weights=None, asl_mode='base', asl_gamma_pos=0.0, asl_gamma_neg=4.0, asl_clip=0.05, asl_margin=0.05):
    """
    Multi-task loss with ASL:
    - regression: quantile loss
    - classification: one-vs-rest multiclass ASL
      0: <1000
      1: 1000~10000
      2: >10000
    """
    y_q = outputs['y_q'][:, -1:, :]
    t = target_last_log.unsqueeze(1) if target_last_log.dim() == 1 else target_last_log

    def qloss(pred, tgt, qs):
        T = tgt.unsqueeze(-1).expand_as(pred)
        errs = []
        for i, q in enumerate(qs):
            e = T[..., i] - pred[..., i]
            errs.append(torch.max((q - 1) * e, q * e))
        return torch.stack(errs, dim=-1).mean()
    loss_reg = qloss(y_q, t, quantiles)
    cls_logits = outputs['cls_logits'][:, -1, :]
    cls_target = torch.zeros_like(target_last_log, dtype=torch.long)
    cls_target[(target_last_log > th1_log) & (target_last_log <= th2_log)] = 1
    cls_target[target_last_log > th2_log] = 2
    loss_cls = multiclass_asymmetric_loss_with_logits(logits=cls_logits, targets=cls_target, class_weights=class_weights, mode=asl_mode, gamma_pos=asl_gamma_pos, gamma_neg=asl_gamma_neg, clip=asl_clip, margin=asl_margin)
    total = lambda_reg * loss_reg + lambda_cls * loss_cls
    info = {'reg': loss_reg.detach(), 'cls': loss_cls.detach(), 'total': total.detach()}
    return (total, info)


MTLASL = TFT

__all__ = ['GLU', 'TemporalLayer', 'GatedResidualNetwork', 'VariableSelectionNetwork', 'ScaledDotProductAttention', 'InterpretableMultiHeadAttention', 'QuantileLoss', 'TFT', 'make_class_weights_h7', 'multiclass_asymmetric_loss_with_logits', 'mtl_reg_cls_loss', 'MTLASL']

