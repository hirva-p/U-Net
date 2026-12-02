"""
Data augmentation, including elastic deformation -- the augmentation the
U-Net paper credits as key to learning invariance with very little
training data (Section 3, "Data Augmentation"):

  "We generate smooth deformations using random displacement vectors on
  a coarse 3 by 3 grid. The displacements are sampled from a Gaussian
  distribution with 10 pixel standard deviation. Per-pixel displacements
  are then computed using bicubic interpolation."

Here we approximate that with a coarse random displacement field, smoothed
with a Gaussian filter, sampled at every pixel via bicubic (spline order 3)
interpolation -- a standard and widely-used implementation of the paper's
description (e.g. Simard et al. 2003, which the paper cites directly).
"""
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates


def elastic_deform(image: np.ndarray, label: np.ndarray, alpha: float = 2000, sigma: float = 40, random_state=None):
    """Apply the same elastic deformation to `image` and `label`.

    alpha: scaling factor for displacement magnitude.
    sigma: Gaussian smoothing std for the displacement field (in pixels).
    """
    if random_state is None:
        random_state = np.random.RandomState(None)

    shape = image.shape
    dx = gaussian_filter((random_state.rand(*shape) * 2 - 1), sigma, mode="reflect") * alpha
    dy = gaussian_filter((random_state.rand(*shape) * 2 - 1), sigma, mode="reflect") * alpha

    y, x = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), indexing="ij")
    indices = np.reshape(y + dy, (-1, 1)), np.reshape(x + dx, (-1, 1))

    image_deformed = map_coordinates(image, indices, order=3, mode="reflect").reshape(shape)
    label_deformed = map_coordinates(label, indices, order=0, mode="reflect").reshape(shape)
    return image_deformed, label_deformed


def random_flip(image: np.ndarray, label: np.ndarray, rng: np.random.RandomState):
    if rng.rand() < 0.5:
        image, label = np.fliplr(image), np.fliplr(label)
    if rng.rand() < 0.5:
        image, label = np.flipud(image), np.flipud(label)
    return image, label


def random_rotate90(image: np.ndarray, label: np.ndarray, rng: np.random.RandomState):
    k = rng.randint(0, 4)
    return np.rot90(image, k), np.rot90(label, k)


class Augment:
    """Joint image+mask augmentation pipeline used during training.

    Elastic deformation is applied with probability `elastic_prob` since
    it is the most aggressive/slow transform; flips and rotations are
    cheap and applied every call.
    """

    def __init__(self, elastic_prob: float = 0.5, alpha: float = 2000, sigma: float = 40, seed=None):
        self.elastic_prob = elastic_prob
        self.alpha = alpha
        self.sigma = sigma
        self.rng = np.random.RandomState(seed)

    def __call__(self, image: np.ndarray, label: np.ndarray):
        image, label = random_flip(image, label, self.rng)
        image, label = random_rotate90(image, label, self.rng)
        if self.rng.rand() < self.elastic_prob:
            image, label = elastic_deform(image, label, self.alpha, self.sigma, self.rng)
        return np.ascontiguousarray(image), np.ascontiguousarray(label)
