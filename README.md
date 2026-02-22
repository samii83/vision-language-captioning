# Vision-Language Image Captioning

PyTorch-based image captioning project using ResNet-50 encoder and a Transformer decoder.

Quick start

1. Create a virtual environment and install requirements:

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

2. Prepare data:
- Place images under `data/images/`.
- Provide COCO-style `data/captions.json` with `images` and `annotations` arrays.

3. Train (example):

```bash
python training/train.py
```

Checkpoints are saved to the `checkpoints/` directory as `best.pth`.

4. Run the API:

```bash
uvicorn api.app:app --host 0.0.0.0 --port 8000 --reload
```

5. Predict (example using `curl`):

```bash
curl -F "file=@/path/to/image.jpg" http://127.0.0.1:8000/predict
```

Files of interest

- [config.py](config.py)
- [models/encoder.py](models/encoder.py)
- [models/decoder.py](models/decoder.py)
- [models/caption_model.py](models/caption_model.py)
- [data/dataset.py](data/dataset.py)
- [training/train.py](training/train.py)
- [inference/predict.py](inference/predict.py)
- [api/app.py](api/app.py)

Notes

- The project expects a COCO-style `captions.json`. For quick experiments you can create a small JSON following MS-COCO structure.
- The code uses NLTK for tokenization; the first run will download the `punkt` tokenizer.
# vision-language-captioning
End-to-end Image Captioning using ResNet-50 encoder and Transformer decoder (PyTorch + FastAPI)
