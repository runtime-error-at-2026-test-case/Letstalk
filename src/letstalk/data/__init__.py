"""Datasets in the common Letstalk format.

A prepared dataset is a directory containing::

    labels.json     {"hello": 0, "thanks": 1, ...}
    index.csv       path,sign,signer   (path relative to the directory)
    landmarks/...   one .npy per clip, shape (T, 543, 3), NaN = not detected

or the same in the packed format (``frames.npy`` holding all clips, see
``letstalk.data.packed``), which is what goes on Google Drive for Colab.

Converters in this package produce that format from Google ISLR parquet
files (``prepare_islr``) and from folders of videos such as BdSLW60/401
(``extract_videos``).
"""

from letstalk.data.dataset import LandmarkDataset, Augmenter, load_index, signer_split

__all__ = ["LandmarkDataset", "Augmenter", "load_index", "signer_split"]
