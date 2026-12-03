import numpy as np

from semantic_ids import add_dedup_digit, fill_missing_images, kmeans, residual_kmeans


def test_kmeans_separates_clear_blobs():
    x = np.array([[0, 0], [0, 0.1], [9, 9], [9, 9.1]], dtype=np.float32)
    centres, labels = kmeans(x, 2, seed=0)
    assert labels[0] == labels[1] != labels[2] == labels[3]
    assert centres.shape == (2, 2)


def test_residual_kmeans_adds_precision_and_is_deterministic():
    x = np.random.default_rng(0).normal(size=(200, 8)).astype(np.float32)
    codes, errors = residual_kmeans(x, levels=3, k=4, seed=1)
    assert codes.shape == (200, 3) and codes.min() >= 0 and codes.max() < 4
    assert errors[0] > errors[1] > errors[2]
    assert (codes == residual_kmeans(x, levels=3, k=4, seed=1)[0]).all()


def test_dedup_digit_makes_every_code_unique():
    codes = np.array([[1, 2, 3]] * 3 + [[4, 5, 6]])
    full = add_dedup_digit(codes, seed=0)
    assert sorted(full[:3, 3].tolist()) == [0, 1, 2]
    assert full[3, 3] == 0
    assert len(np.unique(full, axis=0)) == 4


def test_missing_images_take_the_text_vector():
    image = np.array([[1.0, 0.0], [0.0, 0.0]])
    text = np.array([[0.0, 1.0], [0.6, 0.8]])
    out = fill_missing_images(image, text, np.array([True, False]))
    assert out.tolist() == [[1.0, 0.0], [0.6, 0.8]]
    assert image[1].tolist() == [0.0, 0.0]  # input untouched
