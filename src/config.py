import os

DATASET_DIR = os.environ.get("DATASET_DIR", "/kaggle/input/your-dataset")
IMAGES_DIR = os.environ.get("IMAGES_DIR", "")
METADATA_CSV = os.environ.get("METADATA_CSV", "")
MODEL_ID = os.environ.get("MODEL_ID", "google/medgemma-1.5-4b-it")
USE_FP16 = os.environ.get("USE_FP16", "true").lower() == "true"
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "8"))
TOP_K = int(os.environ.get("TOP_K", "3"))
INDEX_PATH = os.environ.get("INDEX_PATH", "./artifacts/index.faiss")
EMB_PATH = os.environ.get("EMB_PATH", "./artifacts/embeddings.npy")
META_PATH = os.environ.get("META_PATH", "./artifacts/metadata.jsonl")
INDEX_TYPE = os.environ.get("INDEX_TYPE", "flat_ip")
N_LIST = int(os.environ.get("N_LIST", "100"))
N_PROBE = int(os.environ.get("N_PROBE", "10"))
