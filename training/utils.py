import os
import torch
from nltk.translate.bleu_score import corpus_bleu
from typing import List


def save_checkpoint(state: dict, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(state, path)


def load_checkpoint(path: str, device='cpu'):
    return torch.load(path, map_location=device)


def compute_bleu(references: List[List[str]], hypotheses: List[List[str]]) -> float:
    # references: list of list of reference tokens (each inner is list of ref variants)
    # hypotheses: list of hypothesis token lists
    # Convert to BLEU format: list of list(list)
    refs = [[r] for r in references]
    score = corpus_bleu(refs, hypotheses)
    return score
