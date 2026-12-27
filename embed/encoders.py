"""Pretrained encoders used for item and query vectors.

Text: BAAI/bge-small-en-v1.5 (384 dims). bge expects an instruction in
front of short search queries but not in front of documents.
Image: OpenCLIP ViT-B-32 trained on LAION-2B (512 dims). Its text tower
maps a query into the same space as the product photos, so a text query
can be compared with images directly.

All vectors are L2-normalised, so cosine similarity = dot product.
Heavy libraries are imported only when an encoder is created.
"""
import os

import numpy as np

TEXT_MODEL = "BAAI/bge-small-en-v1.5"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
CLIP_MODEL = ("ViT-B-32", "laion2b_s34b_b79k")


def mps_works():
    """MPS can be 'available' and still fail: PyTorch builds whose Metal
    kernels need a newer macOS raise on the first embedding lookup
    ("... language version 3.2 which is incompatible with this OS")."""
    import torch

    if not torch.backends.mps.is_available():
        return False
    try:
        table = torch.nn.Embedding(4, 2).to("mps")
        table(torch.tensor([1, 2], device="mps")).sum().item()
        return True
    except RuntimeError:
        return False


def limit_cpu_threads():
    """VITRIN_TORCH_THREADS caps the threads one PyTorch call uses on the CPU.

    By default every call may use all cores; in the API several requests
    encode at once, each asking for every core, and they slow each other
    down (oversubscription). Unset keeps PyTorch's default."""
    import torch

    n = os.environ.get("VITRIN_TORCH_THREADS")
    if n:
        torch.set_num_threads(int(n))


def best_device():
    """VITRIN_DEVICE=cpu|mps|cuda overrides the automatic choice."""
    import torch

    limit_cpu_threads()

    if os.environ.get("VITRIN_DEVICE"):
        return os.environ["VITRIN_DEVICE"]
    if mps_works():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class TextEncoder:
    dim = 384

    def __init__(self, model_name=TEXT_MODEL, device=None, max_seq_length=256):
        from sentence_transformers import SentenceTransformer

        device = device or best_device()
        print(f"text encoder on {device}")
        self.model = SentenceTransformer(model_name, device=device)
        self.model.max_seq_length = max_seq_length

    def encode_docs(self, texts, batch_size=128, show_progress=True):
        return self.model.encode(
            list(texts), batch_size=batch_size, normalize_embeddings=True,
            show_progress_bar=show_progress, convert_to_numpy=True,
        ).astype(np.float32)

    def encode_query(self, query):
        return self.model.encode([BGE_QUERY_PREFIX + query], normalize_embeddings=True)[0].astype(np.float32)


class ClipEncoder:
    dim = 512

    def __init__(self, model=CLIP_MODEL, device=None):
        import open_clip
        import torch

        self.torch = torch
        self.device = device or best_device()
        print(f"CLIP encoder on {self.device}")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(model[0], pretrained=model[1])
        self.model = self.model.to(self.device).eval()
        self.tokenizer = open_clip.get_tokenizer(model[0])

    def _normalise(self, x):
        x = x / x.norm(dim=-1, keepdim=True)
        return x.float().cpu().numpy()

    def encode_images(self, pil_images):
        batch = self.torch.stack([self.preprocess(img) for img in pil_images]).to(self.device)
        with self.torch.no_grad():
            return self._normalise(self.model.encode_image(batch))

    def encode_query(self, query):
        tokens = self.tokenizer([query]).to(self.device)
        with self.torch.no_grad():
            return self._normalise(self.model.encode_text(tokens))[0]
