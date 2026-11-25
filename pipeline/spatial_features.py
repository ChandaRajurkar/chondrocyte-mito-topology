"""
Spatial relationship features between mitochondria and nucleus.

Quantifies HOW mitochondria are distributed relative to the nucleus:
  - Perinuclear concentration (energy supply near transcription)
  - Radial distribution profile (concentrated vs dispersed)
  - Mito mass centroid relative to nucleus centroid
  - Distribution polarity (asymmetric clustering)

Biological hypothesis:
  - Inflammation → perinuclear concentration (NF-κB energy demands)
  - Senescence → scattered, dispersed fragments
  - Control → balanced distribution

Dependencies: numpy, scipy, skimage
"""
import numpy as np
from scipy import ndimage as ndi
from skimage import measure

from . import config as C

PXUM = C.MICRONS_PER_PIXEL

_NAN_FEATURES = dict(
    spatial_perinuclear_density=np.nan,
    spatial_perinuclear_intensity_ratio=np.nan,
    spatial_mito_centroid_dist=np.nan,
    spatial_mito_dispersion=np.nan,
    spatial_mito_polarity=np.nan,
    spatial_mito_radial_cv=np.nan,
    spatial_peripheral_density=np.nan,
    spatial_perinuclear_frac=np.nan,
)

# Perinuclear zone definition: pixels within this distance of nucleus border
_PERINUC_RADIUS = 20  # pixels


def _nucleus_centroid(nuc_mask):
    """Centroid (row, col) of the nucleus mask."""
    coords = np.argwhere(nuc_mask)
    if len(coords) == 0:
        return None
    return coords.mean(axis=0)


def _distance_from_nucleus_border(nuc_mask, shape):
    """
    Distance transform from the nucleus border outward.
    Pixels inside the nucleus get negative distance (inside = negative).
    """
    # Distance from nucleus border (outside: positive, inside: 0)
    border_dist = ndi.distance_transform_edt(~nuc_mask)
    return border_dist


def spatial_features(cell_mask, nuc_mask, mito_binary, mito_intensity):
    """
    Compute spatial relationship features between mitochondria and nucleus
    for a single cell.

    Parameters
    ----------
    cell_mask : 2D bool array
        Binary mask of the cell footprint.
    nuc_mask : 2D bool array
        Binary mask of the nucleus.
    mito_binary : 2D bool array
        Binary mask of mitochondria (full image — will be intersected with cell_mask).
    mito_intensity : 2D float array
        Mitochondrial channel intensity image.

    Returns
    -------
    dict : Feature name → value.  All keys prefixed with 'spatial_'.
    """
    # Restrict to this cell
    mito_in_cell = mito_binary & cell_mask
    nuc_in_cell = nuc_mask & cell_mask

    mito_pixels = mito_in_cell.sum()
    nuc_pixels = nuc_in_cell.sum()

    if mito_pixels < 5 or nuc_pixels < 5:
        return _NAN_FEATURES.copy()

    # --- 1. Perinuclear density ---
    # Distance from nucleus border
    nuc_border_dist = _distance_from_nucleus_border(nuc_in_cell, cell_mask.shape)

    # Perinuclear zone: within _PERINUC_RADIUS of nucleus, outside nucleus, inside cell
    perinuc_zone = (nuc_border_dist <= _PERINUC_RADIUS) & (~nuc_in_cell) & cell_mask
    peripheral_zone = (nuc_border_dist > _PERINUC_RADIUS) & cell_mask

    # Mito pixels in each zone
    mito_perinuc = (mito_in_cell & perinuc_zone).sum()
    mito_peripheral = (mito_in_cell & peripheral_zone).sum()

    perinuc_area = perinuc_zone.sum()
    peripheral_area = peripheral_zone.sum()

    # Perinuclear mito density (mito pixels per zone area)
    perinuc_density = float(mito_perinuc / perinuc_area) if perinuc_area > 0 else np.nan
    periph_density = float(mito_peripheral / peripheral_area) if peripheral_area > 0 else np.nan

    # Perinuclear fraction of total mito
    perinuc_frac = float(mito_perinuc / mito_pixels) if mito_pixels > 0 else np.nan

    # --- 2. Perinuclear intensity ratio ---
    # Mean mito intensity in perinuclear zone vs peripheral zone
    perinuc_mask_mito = mito_in_cell & perinuc_zone
    periph_mask_mito = mito_in_cell & peripheral_zone

    perinuc_int = float(mito_intensity[perinuc_mask_mito].mean()) if perinuc_mask_mito.sum() > 0 else np.nan
    periph_int = float(mito_intensity[periph_mask_mito].mean()) if periph_mask_mito.sum() > 0 else np.nan

    perinuc_intensity_ratio = np.nan
    if not np.isnan(perinuc_int) and not np.isnan(periph_int) and periph_int > 0:
        perinuc_intensity_ratio = float(perinuc_int / periph_int)

    # --- 3. Mito centroid distance from nucleus centroid ---
    nuc_centroid = _nucleus_centroid(nuc_in_cell)
    if nuc_centroid is None:
        return _NAN_FEATURES.copy()

    mito_coords = np.argwhere(mito_in_cell)
    if len(mito_coords) == 0:
        return _NAN_FEATURES.copy()

    # Weighted centroid (by intensity)
    mito_intensities = mito_intensity[mito_in_cell]
    total_int = mito_intensities.sum()
    if total_int > 0:
        mito_centroid = np.average(mito_coords, axis=0, weights=mito_intensities)
    else:
        mito_centroid = mito_coords.mean(axis=0)

    centroid_dist = float(np.linalg.norm(mito_centroid - nuc_centroid))
    if PXUM:
        centroid_dist *= PXUM

    # --- 4. Mito dispersion index ---
    # Coefficient of variation of mito-to-nucleus distances
    dists_to_nuc = np.sqrt(
        (mito_coords[:, 0] - nuc_centroid[0]) ** 2 +
        (mito_coords[:, 1] - nuc_centroid[1]) ** 2
    )
    mean_dist = dists_to_nuc.mean()
    std_dist = dists_to_nuc.std()
    dispersion = float(std_dist / mean_dist) if mean_dist > 0 else np.nan

    # --- 5. Mito polarity ---
    # Compute the asymmetry of mito distribution around the nucleus.
    # Use the angle distribution of mito pixels relative to nucleus centroid.
    dy = mito_coords[:, 0] - nuc_centroid[0]
    dx = mito_coords[:, 1] - nuc_centroid[1]
    angles = np.arctan2(dy, dx)  # -π to π

    # Resultant vector length (0 = perfectly symmetric, 1 = all on one side)
    mean_x = np.mean(np.cos(angles))
    mean_y = np.mean(np.sin(angles))
    polarity = float(np.sqrt(mean_x ** 2 + mean_y ** 2))

    # --- 6. Radial distribution CV ---
    # Divide cell into concentric rings and measure mito density in each
    n_rings = 5
    max_dist = dists_to_nuc.max() if len(dists_to_nuc) > 0 else 1
    ring_edges = np.linspace(0, max_dist + 1, n_rings + 1)

    ring_densities = []
    for i in range(n_rings):
        ring_mask_dists = (dists_to_nuc >= ring_edges[i]) & (dists_to_nuc < ring_edges[i + 1])
        ring_mito = ring_mask_dists.sum()

        # Total cell pixels in this ring (for normalisation)
        cell_coords = np.argwhere(cell_mask)
        cell_dists = np.sqrt(
            (cell_coords[:, 0] - nuc_centroid[0]) ** 2 +
            (cell_coords[:, 1] - nuc_centroid[1]) ** 2
        )
        ring_cell = ((cell_dists >= ring_edges[i]) & (cell_dists < ring_edges[i + 1])).sum()
        if ring_cell > 0:
            ring_densities.append(ring_mito / ring_cell)

    radial_cv = np.nan
    if len(ring_densities) >= 2:
        arr = np.array(ring_densities)
        if arr.mean() > 0:
            radial_cv = float(arr.std() / arr.mean())

    return dict(
        spatial_perinuclear_density=perinuc_density,
        spatial_perinuclear_intensity_ratio=perinuc_intensity_ratio,
        spatial_mito_centroid_dist=centroid_dist,
        spatial_mito_dispersion=dispersion,
        spatial_mito_polarity=polarity,
        spatial_mito_radial_cv=radial_cv,
        spatial_peripheral_density=periph_density,
        spatial_perinuclear_frac=perinuc_frac,
    )
