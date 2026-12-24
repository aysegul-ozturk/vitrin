"""Item vectors for recommendation, from the week 5 embeddings.

Rows follow `ids` (the recommendable catalog). Items without a vector get
a zero row and has_image / has_text flags say so. `fused(alpha)` joins
text and image as [sqrt(alpha) * text, sqrt(1 - alpha) * image] and
renormalises, so a dot product between two fused vectors equals
alpha * text_cosine + (1 - alpha) * image_cosine when both have images;
items without an image fall back to their text vector.
"""
import numpy as np

from embed.build import load_saved


def _aligned(ids, saved_ids, vectors):
    index = {a: r for r, a in enumerate(saved_ids)}
    out = np.zeros((len(ids), vectors.shape[1]), dtype=np.float32)
    present = np.zeros(len(ids), dtype=bool)
    for row, a in enumerate(ids):
        r = index.get(a)
        if r is not None:
            out[row] = vectors[r]
            present[row] = True
    return out, present


def normalise(m):
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    return np.divide(m, norms, out=np.zeros_like(m), where=norms > 0)


class ItemVectors:
    def __init__(self, ids, text, image, has_text, has_image):
        self.ids = list(ids)
        self.index = {a: r for r, a in enumerate(self.ids)}
        self.text, self.image = text, image
        self.has_text, self.has_image = has_text, has_image

    @classmethod
    def load(cls, ids, text_name="text_full", image_name="image_clip"):
        text, has_text = _aligned(ids, *load_saved(text_name))
        image, has_image = _aligned(ids, *load_saved(image_name))
        return cls(ids, text, image, has_text, has_image)

    def fused(self, alpha=0.5):
        joined = np.hstack([np.sqrt(alpha) * self.text, np.sqrt(1 - alpha) * self.image])
        return normalise(joined).astype(np.float32)
