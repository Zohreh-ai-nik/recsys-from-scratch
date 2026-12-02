"""FashionCLIP image and text embeddings for every article.

Images are read from the unzipped competition folder (default) or straight from the zip.
Output: data/processed/fashionclip.npz with article_id, image, text, has_image.
Vectors are L2-normalised; items without an image get an all-zero image vector.

Usage: python src/embed_items.py [--images FOLDER_OR_ZIP]
"""
import argparse
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

MODEL = "patrickjohncyh/fashion-clip"
TEXT_FIELDS = ["prod_name", "product_type_name", "colour_group_name",
               "graphical_appearance_name", "detail_desc"]
ROOT = Path(__file__).resolve().parent.parent


def article_text(row: pd.Series) -> str:
    """One description per article. CLIP cuts it at 77 tokens, so short facts go first."""
    return ". ".join(str(row[f]).strip() for f in TEXT_FIELDS if pd.notna(row[f]))


class ItemImages(Dataset):
    """(position, transformed image or None if the source has no image).

    `source` is a folder containing images/, or a zip with the same layout.
    """

    def __init__(self, source, article_ids, transform):
        self.source, self.ids, self.transform = Path(source), list(article_ids), transform
        self._zip = None  # opened lazily so each loader worker gets its own handle

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        name = f"images/{self.ids[i][:3]}/{self.ids[i]}.jpg"
        try:
            if self.source.is_dir():
                raw = (self.source / name).read_bytes()
            else:
                if self._zip is None:
                    self._zip = zipfile.ZipFile(self.source)
                raw = self._zip.read(name)
        except (KeyError, FileNotFoundError):
            return i, None
        return i, self.transform(Image.open(io.BytesIO(raw)).convert("RGB"))


def _features(out):
    """transformers returns a tensor (v4) or an output object (v5)."""
    return out if torch.is_tensor(out) else out.pooler_output


@torch.no_grad()
def main(source: Path, batch_size: int, workers: int, limit: int | None):
    from transformers import CLIPModel, CLIPProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(MODEL).eval().to(device)
    processor = CLIPProcessor.from_pretrained(MODEL)
    articles = pd.read_csv(ROOT / "data/raw/articles.csv", dtype={"article_id": str})
    if limit:
        articles = articles.head(limit)
    ids, n = articles["article_id"].tolist(), len(articles)
    dim = model.config.projection_dim

    texts = [article_text(r) for _, r in articles.iterrows()]
    text = np.zeros((n, dim), dtype=np.float32)
    for start in range(0, n, batch_size):
        tokens = processor(text=texts[start:start + batch_size], padding=True,
                           truncation=True, max_length=77, return_tensors="pt").to(device)
        vec = _features(model.get_text_features(**tokens))
        text[start:start + batch_size] = torch.nn.functional.normalize(vec, dim=-1).cpu().numpy()
    print(f"text done: {n:,}", flush=True)

    def transform(im):
        return processor(images=im, return_tensors="pt")["pixel_values"][0]

    def collate(batch):
        found = [(i, x) for i, x in batch if x is not None]
        if not found:
            return [], None
        return [i for i, _ in found], torch.stack([x for _, x in found])

    image = np.zeros((n, dim), dtype=np.float32)
    has_image = np.zeros(n, dtype=bool)
    loader = DataLoader(ItemImages(source, ids, transform), batch_size=batch_size,
                        num_workers=workers, collate_fn=collate)
    for step, (rows, pixels) in enumerate(loader):
        if rows:
            with torch.autocast(device, enabled=device == "cuda"):
                vec = _features(model.get_image_features(pixel_values=pixels.to(device)))
            image[rows] = torch.nn.functional.normalize(vec.float(), dim=-1).cpu().numpy()
            has_image[rows] = True
        if step % 100 == 0:
            print(f"images {step * batch_size:,}/{n:,}", flush=True)

    # about 0.4% of articles have no image; far more means an incomplete copy
    if (~has_image).mean() > 0.02:
        raise RuntimeError(f"{(~has_image).sum():,} of {n:,} images missing: is {source} complete?")
    out = ROOT / "data/processed" / (f"fashionclip_first{limit}.npz" if limit else "fashionclip.npz")
    np.savez(out, article_id=np.array(ids), image=image, text=text, has_image=has_image)
    print(f"saved {out}: {n:,} articles, {n - has_image.sum():,} without an image")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--images", type=Path,
                   default=ROOT / "data/h-and-m-personalized-fashion-recommendations")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--limit", type=int, help="smoke test on the first N articles")
    a = p.parse_args()
    main(a.images, a.batch_size, a.workers, a.limit)
