import os

# Paths
ROOT_DIR = os.path.dirname(__file__)
DATA_DIR = os.path.join(ROOT_DIR, "data")
IMAGES_DIR = os.path.join(DATA_DIR, "images")
ANNOTATIONS = os.path.join(DATA_DIR, "captions.json")

# Model / training hyperparameters
IMAGE_SIZE = 224
ENCODER_EMBED_DIM = 512
DECODER_EMBED_DIM = 512
NUM_HEADS = 8
FF_DIM = 2048
NUM_LAYERS = 6
MAX_SEQ_LEN = 50
DROPOUT = 0.1

BATCH_SIZE = 32
EPOCHS = 30
LR = 1e-4
PATIENCE = 5
DEVICE = "cuda" if __import__("torch").cuda.is_available() else "cpu"

# Vocab
PAD_TOKEN = "<pad>"
SOS_TOKEN = "<sos>"
EOS_TOKEN = "<eos>"
UNK_TOKEN = "<unk>"
MIN_WORD_FREQ = 5

# Checkpoints
CHECKPOINT_DIR = os.path.join(ROOT_DIR, "checkpoints")
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
