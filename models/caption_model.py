"""High-level captioning model connecting encoder and decoder."""
import torch
import torch.nn as nn
from .encoder import ResNetEncoder
from .decoder import TransformerDecoderModel


class CaptionModel(nn.Module):
    def __init__(self, vocab_size: int, encoder_embed_dim: int = 512, decoder_embed_dim: int = 512, **decoder_kwargs):
        super().__init__()
        self.encoder = ResNetEncoder(embed_dim=encoder_embed_dim)
        # Project encoder embedding to decoder embedding dim if different
        if encoder_embed_dim != decoder_embed_dim:
            self.enc2dec = nn.Linear(encoder_embed_dim, decoder_embed_dim)
        else:
            self.enc2dec = None
        self.decoder = TransformerDecoderModel(vocab_size=vocab_size, embed_dim=decoder_embed_dim, **decoder_kwargs)

    def forward(self, images: torch.Tensor, tgt_tokens: torch.Tensor, tgt_mask=None, tgt_key_padding_mask=None):
        enc = self.encoder(images)  # (B, D)
        if self.enc2dec is not None:
            enc = self.enc2dec(enc)
        # Expand encoder memory to sequence length 1: (B, S=1, D)
        memory = enc.unsqueeze(1)
        logits = self.decoder(tgt_tokens, memory, tgt_mask=tgt_mask, tgt_key_padding_mask=tgt_key_padding_mask)
        return logits


if __name__ == "__main__":
    import torch
    m = CaptionModel(vocab_size=5000)
    imgs = torch.randn(2, 3, 224, 224)
    tgt = torch.randint(0, 5000, (2, 12))
    out = m(imgs, tgt)
    print(out.shape)
