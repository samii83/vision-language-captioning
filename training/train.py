"""Training loop for image captioning with teacher forcing and BLEU evaluation."""
import os
import time
import math
import random
from typing import Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

from models.caption_model import CaptionModel
from data.dataset import CocoCaptionDataset, Vocab, collate_fn
from training.utils import save_checkpoint, compute_bleu
import config
import nltk


def train_one_epoch(model: nn.Module, dataloader: DataLoader, criterion, optimizer, device, teacher_forcing_ratio=0.5):
    model.train()
    total_loss = 0.0
    for images, captions, lengths in tqdm(dataloader, desc="Train"):
        images = images.to(device)
        captions = captions.to(device)
        optimizer.zero_grad()

        # Prepare decoder inputs and targets
        tgt_input = captions[:, :-1]
        tgt_target = captions[:, 1:]

        logits = model(images, tgt_input)
        # Flatten
        logits = logits.view(-1, logits.size(-1))
        tgt_target = tgt_target.contiguous().view(-1)
        loss = criterion(logits, tgt_target)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(dataloader)


def evaluate(model: nn.Module, dataloader: DataLoader, vocab: Vocab, device):
    model.eval()
    refs = []
    hyps = []
    with torch.no_grad():
        for images, captions, lengths in tqdm(dataloader, desc="Eval"):
            images = images.to(device)
            captions = captions.to(device)
            # Greedy decode
            batch_size = images.size(0)
            max_len = captions.size(1)
            preds = torch.full((batch_size, max_len), vocab.stoi.get('<pad>'), dtype=torch.long, device=device)
            preds[:, 0] = vocab.stoi.get('<sos>')
            for t in range(1, max_len):
                logits = model(images, preds[:, :t])
                next_tok = logits[:, -1, :].argmax(dim=-1)
                preds[:, t] = next_tok

            # Convert tokens to words
            for i in range(batch_size):
                # reference: remove special tokens
                ref_tokens = [w for w in captions[i].cpu().tolist() if w not in (vocab.stoi.get('<pad>'),)]
                hyp_tokens = []
                for tok in preds[i].cpu().tolist():
                    if tok == vocab.stoi.get('<eos>'):
                        break
                    hyp_tokens.append(vocab.itos[tok] if tok < len(vocab.itos) else '<unk>')
                # build reference text tokens
                refs.append([ [vocab.itos[t] if t < len(vocab.itos) else '<unk>' for t in ref_tokens] ])
                hyps.append(hyp_tokens)
    # compute BLEU
    bleu = compute_bleu([r[0] for r in refs], hyps)
    return bleu


def build_vocab_from_annotations(annotations_file: str, min_freq: int = 5):
    with open(annotations_file, 'r', encoding='utf-8') as f:
        ann = json.load(f)
    captions = [a['caption'] for a in ann.get('annotations', [])]
    specials = ['<pad>', '<sos>', '<eos>', '<unk>']
    vocab = Vocab(specials=specials)
    vocab.build_from_captions(captions, min_freq=min_freq)
    return vocab


def main():
    nltk.download('punkt')
    device = config.DEVICE

    # Build or load vocab
    # For brevity, user should prepare data/annotations.json in COCO format
    vocab = Vocab(specials=['<pad>', '<sos>', '<eos>', '<unk>'])
    # If annotations exist, build vocab
    if os.path.exists(config.ANNOTATIONS):
        with open(config.ANNOTATIONS, 'r', encoding='utf-8') as f:
            ann = json.load(f)
        captions = [a['caption'] for a in ann.get('annotations', [])]
        vocab.build_from_captions(captions, min_freq=config.MIN_WORD_FREQ)

    train_dataset = CocoCaptionDataset(config.ANNOTATIONS, config.IMAGES_DIR, vocab)
    val_dataset = CocoCaptionDataset(config.ANNOTATIONS, config.IMAGES_DIR, vocab)

    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, shuffle=True, collate_fn=lambda b: collate_fn(b, pad_idx=vocab.stoi.get('<pad>')))
    val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE, shuffle=False, collate_fn=lambda b: collate_fn(b, pad_idx=vocab.stoi.get('<pad>')))

    model = CaptionModel(vocab_size=len(vocab), encoder_embed_dim=config.ENCODER_EMBED_DIM, decoder_embed_dim=config.DECODER_EMBED_DIM, num_heads=config.NUM_HEADS, ff_dim=config.FF_DIM, num_layers=config.NUM_LAYERS, dropout=config.DROPOUT, max_len=config.MAX_SEQ_LEN)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss(ignore_index=vocab.stoi.get('<pad>'))
    optimizer = Adam([p for p in model.parameters() if p.requires_grad], lr=config.LR)
    scheduler = ReduceLROnPlateau(optimizer, factor=0.5, patience=2)

    best_bleu = 0.0
    patience = 0
    for epoch in range(1, config.EPOCHS + 1):
        start = time.time()
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        bleu = evaluate(model, val_loader, vocab, device)
        scheduler.step(1.0 - bleu)
        elapsed = time.time() - start
        print(f"Epoch {epoch} TrainLoss {train_loss:.4f} BLEU {bleu:.4f} Time {elapsed:.1f}s")

        # Early stopping
        if bleu > best_bleu:
            best_bleu = bleu
            patience = 0
            save_checkpoint({'epoch': epoch, 'model_state': model.state_dict(), 'vocab': vocab.itos}, os.path.join(config.CHECKPOINT_DIR, 'best.pth'))
        else:
            patience += 1
            if patience >= config.PATIENCE:
                print('Early stopping triggered')
                break


if __name__ == '__main__':
    import json
    main()
