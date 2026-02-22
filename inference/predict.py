"""Inference utilities: greedy decoding for caption generation."""
from typing import List
import torch
import config
from models.caption_model import CaptionModel


class CaptionGenerator:
    def __init__(self, model: CaptionModel, vocab):
        self.model = model
        self.vocab = vocab
        self.device = config.DEVICE

    @torch.no_grad()
    def greedy_decode(self, image_tensor: torch.Tensor, max_len: int = 50) -> List[str]:
        self.model.eval()
        image_tensor = image_tensor.to(self.device).unsqueeze(0)
        preds = torch.full((1, max_len), self.vocab.stoi.get('<pad>'), dtype=torch.long, device=self.device)
        preds[0, 0] = self.vocab.stoi.get('<sos>')
        for t in range(1, max_len):
            logits = self.model(image_tensor, preds[:, :t])
            next_tok = logits[:, -1, :].argmax(dim=-1)
            preds[:, t] = next_tok
            if next_tok.item() == self.vocab.stoi.get('<eos>'):
                break
        # Convert to words
        tokens = [self.vocab.itos[t] if t < len(self.vocab.itos) else '<unk>' for t in preds[0].cpu().tolist()]
        # Trim after eos
        words = []
        for w in tokens:
            if w == '<sos>':
                continue
            if w == '<eos>':
                break
            words.append(w)
        return words


def load_model(checkpoint_path: str, vocab):
    model = CaptionModel(vocab_size=len(vocab))
    model.load_state_dict(torch.load(checkpoint_path, map_location=config.DEVICE)['model_state'])
    model.to(config.DEVICE)
    return model
