"""Look at what the codes group together; save a picture sheet of example items.

Usage: python src/inspect_semantic_ids.py [--out sheet.png]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
IMAGES = ROOT / "data/h-and-m-personalized-fashion-recommendations/images"


def main(out: Path) -> None:
    art = pd.read_csv(ROOT / "data/raw/articles.csv", dtype={"article_id": str})
    t = pd.read_parquet(ROOT / "data/processed/semantic_ids.parquet").merge(
        art[["article_id", "product_code", "prod_name", "product_type_name",
             "colour_group_name"]], on="article_id")
    text = np.load(ROOT / "data/processed/fashionclip.npz")["text"]
    print(f"distinct text vectors: {len(np.unique(text, axis=0)):,} of {len(text):,}")

    for name in ("text", "imgtext"):
        c1, three = f"{name}_c1", [f"{name}_c{i}" for i in (1, 2, 3)]
        sizes = t.groupby(three)["article_id"].transform("size")
        one_product = t[sizes > 1].groupby(three)["product_code"].nunique().eq(1).mean()
        purity = t.groupby(c1)["product_type_name"].agg(lambda s: s.value_counts().iloc[0]).sum() / len(t)
        print(f"\n== {name}: shared 3-digit codes holding a single product: {one_product:.1%}; "
              f"articles matching their first digit's main product type: {purity:.1%}")
        # same randomly chosen articles for both versions, shown with their first digit
        sheet = Image.new("RGB", (4 * 220, 4 * 300), "white")
        draw = ImageDraw.Draw(sheet)
        anchors = t[~t.image_missing].sample(4, random_state=3).index
        for row, anchor in enumerate(anchors):
            group = t[(t[c1] == t.at[anchor, c1]) & ~t.image_missing]
            picks = group.sample(min(4, len(group)), random_state=0)
            print(f" first digit {t.at[anchor, c1]} ({len(group)} articles)")
            for col, item in enumerate(picks.itertuples()):
                print(f"   {item.article_id}  {item.prod_name} | {item.product_type_name} | {item.colour_group_name}")
                img = Image.open(IMAGES / item.article_id[:3] / f"{item.article_id}.jpg").convert("RGB")
                img.thumbnail((210, 270))
                sheet.paste(img, (col * 220 + 5, row * 300 + 20))
                draw.text((col * 220 + 5, row * 300 + 5),
                          f"{getattr(item, c1)}: {item.product_type_name}", fill="black")
        path = out.with_name(f"{out.stem}_{name}.png")
        sheet.save(path)
        print(f" sheet: {path}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT / "data/processed/semantic_id_examples.png")
    main(p.parse_args().out)
