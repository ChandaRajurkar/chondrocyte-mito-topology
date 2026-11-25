"""Loading fields and channels from the dataset folder tree."""
import os
import glob
import numpy as np
from PIL import Image

from . import config as C


def list_fields(condition):
    """Yield (field_name, field_dir) for every field folder in a condition."""
    cond_dir = C.ROOT / condition
    for d in sorted(glob.glob(str(cond_dir / "*"))):
        if os.path.isdir(d):
            yield os.path.basename(d), d


def _load_rgb(path):
    return np.asarray(Image.open(path).convert("RGB")).astype(np.float32)


def load_field(field_name, field_dir):
    """
    Load the 3 measurement channels for a field.

    Returns a dict with single-channel float arrays scaled 0..255:
        mito : red intensity of the PK Mito Red channel
        nuc  : blue intensity of the Hoechst channel
        dic  : grayscale of the DIC channel
    Returns None if the required mito/nucleus channels are missing
    (e.g. the two malformed IL13 fields with no _c3).
    """
    base = os.path.join(field_dir, field_name)
    p_mito = base + C.SUF_MITO
    p_nuc = base + C.SUF_NUC
    p_dic = base + C.SUF_DIC

    if not (os.path.exists(p_mito) and os.path.exists(p_nuc)):
        return None

    mito_rgb = _load_rgb(p_mito)
    nuc_rgb = _load_rgb(p_nuc)
    # mito is rendered in red, nucleus in blue: take the dominant channel
    mito = mito_rgb[..., 0]
    nuc = nuc_rgb[..., 2]

    if os.path.exists(p_dic):
        dic = _load_rgb(p_dic).mean(axis=2)   # grayscale
    else:
        dic = np.zeros_like(mito)

    return {"mito": mito, "nuc": nuc, "dic": dic, "shape": mito.shape}
