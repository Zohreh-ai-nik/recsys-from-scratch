import io
import zipfile

import pandas as pd
from PIL import Image

from embed_items import ItemImages, article_text


def test_article_text_joins_fields_and_skips_missing():
    row = pd.Series({"prod_name": "Strap top", "product_type_name": "Vest top",
                     "colour_group_name": "Black", "graphical_appearance_name": "Solid",
                     "detail_desc": float("nan")})
    assert article_text(row) == "Strap top. Vest top. Black. Solid"


def test_zip_images_reads_by_article_id_and_flags_missing(tmp_path):
    buf = io.BytesIO()
    Image.new("RGB", (4, 6), (255, 0, 0)).save(buf, "JPEG")
    path = tmp_path / "x.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("images/010/0108775015.jpg", buf.getvalue())
    data = ItemImages(path, ["0108775015", "0999999999"], transform=lambda im: im.size)
    assert data[0] == (0, (4, 6))
    assert data[1] == (1, None)


def test_images_can_be_read_from_an_unzipped_folder(tmp_path):
    (tmp_path / "images" / "010").mkdir(parents=True)
    Image.new("RGB", (4, 6)).save(tmp_path / "images" / "010" / "0108775015.jpg")
    data = ItemImages(tmp_path, ["0108775015", "0999999999"], transform=lambda im: im.size)
    assert data[0] == (0, (4, 6))
    assert data[1] == (1, None)
