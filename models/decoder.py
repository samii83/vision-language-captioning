"""Transformer-based decoder for caption generation."""
from typing import Optional
import math
import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, D)
        x = x + self.pe[:, : x.size(1), :]
        return x


class TransformerDecoderModel(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 512,
        num_heads: int = 8,
        ff_dim: int = 2048,
        num_layers: int = 6,
        dropout: float = 0.1,
        max_len: int = 50,
    ):
        super().__init__()
        self.token_embed = nn.Embedding(vocab_size, embed_dim)
        self.pos_enc = PositionalEncoding(embed_dim, max_len=max_len)
        decoder_layer = nn.TransformerDecoderLayer(d_model=embed_dim, nhead=num_heads, dim_feedforward=ff_dim, dropout=dropout)
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        self.fc_out = nn.Linear(embed_dim, vocab_size)
        self.embed_dim = embed_dim

    def forward(self, tgt_tokens: torch.Tensor, memory: torch.Tensor, tgt_mask: Optional[torch.Tensor] = None, tgt_key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Run decoder.

        Args:
            tgt_tokens: (B, T) token ids (without SOS maybe)
            memory: (B, S, D) encoder outputs

        Returns:
            logits: (B, T, V)
        """
        # Embed tokens
        x = self.token_embed(tgt_tokens) * math.sqrt(self.embed_dim)  # (B, T, D)
        x = self.pos_enc(x)

        # PyTorch Transformer expects (T, B, D)
        x = x.permute(1, 0, 2)
        memory = memory.unsqueeze(0) if memory.dim() == 2 else memory.permute(1, 0, 2)

        # Build causal mask if not provided
        if tgt_mask is None:
            T = tgt_tokens.size(1)
            tgt_mask = nn.Transformer.generate_square_subsequent_mask(T).to(x.device)

        out = self.transformer_decoder(x, memory, tgt_mask=tgt_mask, tgt_key_padding_mask=tgt_key_padding_mask)
        out = out.permute(1, 0, 2)  # (B, T, D)
        logits = self.fc_out(out)
        return logits


if __name__ == "__main__":
    dec = TransformerDecoderModel(vocab_size=1000)
    tgt = torch.randint(0, 1000, (2, 12))
    mem = torch.randn(2, 1, 512)
    out = dec(tgt, mem)
    print(out.shape)
