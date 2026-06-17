import torch
import torch.nn as nn
import torch.nn.functional as F


class ModalitySelfAttention(nn.Module):
    def __init__(self, in_dim, hidden_dim, num_heads, dropout=0.3):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.attn = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x):
        h = self.proj(x)
        h_seq = h.unsqueeze(0)
        attn_out, _ = self.attn(h_seq, h_seq, h_seq)
        out = self.norm(h + attn_out.squeeze(0))
        return out


class CrossModalityAttention(nn.Module):
    def __init__(self, hidden_dim, num_heads, dropout=0.3):
        super().__init__()
        self.attn = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, query, context):
        q = query.unsqueeze(1)
        attn_out, attn_weights = self.attn(q, context, context)
        out = self.norm(query + attn_out.squeeze(1))
        return out, attn_weights.squeeze(1)


class MoXGATE(nn.Module):
    def __init__(self, input_dims, hidden_dim=128, num_heads=8, num_classes=5, dropout=0.3):
        super().__init__()
        self.modality_names = list(input_dims.keys())
        self.encoders = nn.ModuleDict(
            {
                name: ModalitySelfAttention(dim, hidden_dim, num_heads, dropout)
                for name, dim in input_dims.items()
            }
        )
        self.cross_attn = nn.ModuleDict(
            {name: CrossModalityAttention(hidden_dim, num_heads, dropout) for name in self.modality_names}
        )
        self.modality_weights = nn.Parameter(torch.zeros(len(self.modality_names)))
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(self, inputs):
        encoded = {name: self.encoders[name](inputs[name]) for name in self.modality_names}
        stacked = torch.stack([encoded[name] for name in self.modality_names], dim=1)

        fused_terms = []
        cross_weights = {}
        for name in self.modality_names:
            fused_m, attn_w = self.cross_attn[name](encoded[name], stacked)
            fused_terms.append(fused_m)
            cross_weights[name] = attn_w

        fused_stack = torch.stack(fused_terms, dim=1)
        modality_importance = F.softmax(self.modality_weights, dim=0)
        fused = torch.einsum("nmd,m->nd", fused_stack, modality_importance)

        logits = self.classifier(fused)
        info = {"modality_importance": modality_importance.detach(), "cross_attention": cross_weights}
        return logits, info


class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, logits, targets):
        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp()
        target_log_probs = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        target_probs = probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        focal_term = (1.0 - target_probs) ** self.gamma
        loss = -focal_term * target_log_probs
        if self.alpha is not None:
            at = self.alpha.to(logits.device)[targets]
            loss = loss * at
        return loss.mean()
