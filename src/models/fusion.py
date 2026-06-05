"""
Transformer Self-Attention Fusion Module.
Performs cross-modal sequence concatenation and Transformer self-attention.
"""

import torch
import torch.nn as nn


class TransformerCrossAttentionFusion(nn.Module):
    """
    Concatenates visual frame tokens and sensor temporal tokens along the sequence dimension,
    applying multi-head Transformer Encoder self-attention.
    """
    def __init__(self, d_model=256, nhead=8, dim_feedforward=512, num_layers=2):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, video_seq, sensor_seq):
        # video_seq: (B, F, d_model), sensor_seq: (B, 1, d_model)
        combined_seq = torch.cat((video_seq, sensor_seq), dim=1) # (B, F + 1, d_model)
        out_seq = self.transformer(combined_seq)
        pooled = out_seq.mean(dim=1)  # Mean pooling over temporal sequence
        return pooled
