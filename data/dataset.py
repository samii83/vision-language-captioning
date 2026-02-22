"""MS-COCO style dataset loader with vocabulary and collate_fn."""
from typing import List, Dict, Tuple
import json
import os
import nltk
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from collections import Counter
import re


class Vocab:
    def __init__(self, specials: List[str] = None):
        self.itos = []
        self.stoi = {}
        self.freqs = Counter()
        if specials:
            for t in specials:
                self.add_token(t)

    def add_token(self, token: str):
        if token in self.stoi:
            return
        idx = len(self.itos)
        self.itos.append(token)
        self.stoi[token] = idx

    def build_from_captions(self, captions: List[str], min_freq: int = 1):
        for c in captions:
            tokens = self.tokenize(c)
            self.freqs.update(tokens)
        for token, freq in self.freqs.items():
            if token not in self.stoi and freq >= min_freq:
                self.add_token(token)

    def tokenize(self, text: str) -> List[str]:
        text = text.lower()
        text = re.sub(r"[^a-z0-9 ]+", " ", text)
        toks = nltk.word_tokenize(text)
        return toks

    def __len__(self):
        return len(self.itos)


class CocoCaptionDataset(Dataset):
    def __init__(self, annotations_file: str, images_root: str, vocab: Vocab, transform=None, max_len: int = 50):
        with open(annotations_file, "r", encoding="utf-8") as f:
            ann = json.load(f)
        # Expect MS-COCO format: {'images': [...], 'annotations': [...]}
        self.images = {img['id']: img for img in ann.get('images', [])}
        self.annotations = ann.get('annotations', [])
        self.images_root = images_root
        self.vocab = vocab
        self.transform = transform or transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])
        self.max_len = max_len

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, idx: int):
        ann = self.annotations[idx]
        img_info = self.images[ann['image_id']]
        file_name = img_info.get('file_name')
        img_path = os.path.join(self.images_root, file_name)
        img = Image.open(img_path).convert('RGB')
        img = self.transform(img)
        caption = ann['caption']
        tokens = [self.vocab.stoi.get('<sos>')]
        for t in self.vocab.tokenize(caption):
            tokens.append(self.vocab.stoi.get(t, self.vocab.stoi.get('<unk>')))
            if len(tokens) >= self.max_len - 1:
                break
        tokens.append(self.vocab.stoi.get('<eos>'))
        tokens = torch.tensor(tokens, dtype=torch.long)
        return img, tokens


def collate_fn(batch, pad_idx: int = 0):
    images, captions = zip(*batch)
    images = torch.stack(images, 0)
    lengths = [len(c) for c in captions]
    max_len = max(lengths)
    padded = torch.full((len(captions), max_len), pad_idx, dtype=torch.long)
    for i, c in enumerate(captions):
        padded[i, : c.size(0)] = c
    return images, padded, torch.tensor(lengths, dtype=torch.long)


if __name__ == "__main__":
    # Quick smoke test requires a captions.json in same folder
    nltk.download('punkt')
    print('Dataset module loaded')
