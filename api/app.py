"""FastAPI app exposing /predict endpoint for image captioning."""
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from PIL import Image
import io
import torch
from torchvision import transforms

import config
from inference.predict import CaptionGenerator, load_model
from data.dataset import Vocab

app = FastAPI()

# Load vocab and model at startup if checkpoint exists
VOCAB = None
GENERATOR = None


def load_resources():
    global VOCAB, GENERATOR
    # Load vocab from checkpoint if available
    ckpt = None
    try:
        import os
        ckpt_path = os.path.join(config.CHECKPOINT_DIR, 'best.pth')
        if os.path.exists(ckpt_path):
            ckpt = torch.load(ckpt_path, map_location=config.DEVICE)
            itos = ckpt.get('vocab', None)
            if itos:
                VOCAB = Vocab(specials=[])
                VOCAB.itos = itos
                VOCAB.stoi = {t: i for i, t in enumerate(itos)}
        else:
            # fallback small vocab
            VOCAB = Vocab(specials=['<pad>', '<sos>', '<eos>', '<unk>'])
    except Exception:
        VOCAB = Vocab(specials=['<pad>', '<sos>', '<eos>', '<unk>'])

    # Load model if checkpoint exists
    if ckpt is not None:
        model = load_model(ckpt_path, VOCAB)
        GENERATOR = CaptionGenerator(model, VOCAB)


@app.on_event("startup")
def startup_event():
    load_resources()


@app.post('/predict')
async def predict(file: UploadFile = File(...)):
    if file.content_type.split('/')[0] != 'image':
        raise HTTPException(status_code=400, detail='File must be an image')
    data = await file.read()
    try:
        img = Image.open(io.BytesIO(data)).convert('RGB')
    except Exception:
        raise HTTPException(status_code=400, detail='Invalid image')

    transform = transforms.Compose([
        transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
        transforms.ToTensor(),
    ])
    img_t = transform(img)

    if GENERATOR is None:
        raise HTTPException(status_code=500, detail='Model not loaded')

    words = GENERATOR.greedy_decode(img_t, max_len=config.MAX_SEQ_LEN)
    caption = ' '.join(words)
    return JSONResponse({'caption': caption})
