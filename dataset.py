# -*- coding: utf-8 -*-
"""
ASPRS 2026 GeoChallenge - Burnmakers
Module: dataset.py

Purpose:
    Implement a PyTorch Dataset for Sentinel-2 fire
    segmentation using direct GeoTIFF window reading
    and original MTBS vector fire perimeter references.

Experiments:
    T0       : 10 spectral channels at 10 m

Reference:
    Original MTBS fire perimeter shapefile.
    Original CRS: EPSG:4269.
    Event identifier: event_id.
"""


# %% 01. Import libraries

import os
import re
import random

from pathlib import Path
from collections import defaultdict, OrderedDict

import numpy as np
import pandas as pd
import geopandas as gpd

import rasterio
import torch

from shapely import wkb

from shapely.geometry import (
    box,
    shape,
    Polygon,
    MultiPolygon,
)

from shapely.ops import unary_union, transform

from pyproj import CRS, Transformer

from rasterio.features import rasterize, shapes
from rasterio.windows import Window

from torch.utils.data import Dataset, DataLoader

from tqdm import tqdm

from config import (
    INPUT_DIR,
    INPUT_SPLIT_DIRS,
    INSPECTION_DIR,
    REFERENCE_CHECK_DIR,
    REFERENCE_SHP_PATH,
    REFERENCE_URI,
    REFERENCE_ID_FIELD,
    RASTERIZE_ALL_TOUCHED,
    REPAIR_INVALID_GEOMETRIES,
    INVALID_GEOMETRY_AS_NODATA,
    AREA_CRS,
    SQUARE_METRES_PER_ACRE,
    SPLITS,
    TEMPORAL_STAGES,
    USE_COMMON_VALID_MASK,
    SPECTRAL_BANDS,
    SPECTRAL_BAND_INDICES,
    SCL_BAND_INDEX,
    EXPECTED_TOTAL_BANDS,
    SPATIAL_RESOLUTION_M,
    PATCH_SIZE,
    PATCH_STRIDE,
    EXPERIMENTS,
    BATCH_SIZE,
    NUM_WORKERS,
    RANDOM_SEED,
    PIN_MEMORY,
    PERSISTENT_WORKERS,
    PREFETCH_FACTOR,
    VALID_SCL_CLASSES,
    REFLECTANCE_SCALE,
    REFLECTANCE_MIN,
    REFLECTANCE_MAX,
    USE_AUGMENTATION,
    FLIP_PROBABILITY,
    ROTATION_PROBABILITY,
    RASTER_CACHE_SIZE,
    BURNED_LABEL,
    UNBURNED_LABEL,
    IGNORE_LABEL,
    validate_reference,
    validate_settings,
)


# %% 02. File naming convention

SUPPORTED_EXTENSIONS = {
    ".tif",
    ".tiff",
}

FILENAME_PATTERN = re.compile(
    r"^(?P<event_id>.+?)_"
    r"(?P<stage>t0)_"
    r"(?P<date>\d{4}[-_]\d{2}[-_]\d{2})$",
    flags=re.IGNORECASE,
)

# NOTE: Example filename:
# AL3352808589020240328_t0_2024-08-11.tif


# %% 03. Normalize event identifiers

def normalize_event_id(value) -> str:
    """
    Normalize event identifiers for spatial matching.

    """

    if pd.isna(value):

        raise ValueError(
            "Missing fire event identifier."
        )

    event_id = str(value).strip().upper()

    if not event_id:

        raise ValueError(
            "Empty fire event identifier."
        )

    return event_id


# %% 04. Discover T0 observations

def discover_pairs() -> dict[str, list[dict]]:
    """
    Discover exactly one T0 image per fire event.

    Returns
    -------
    dict
        Fire events grouped by existing dataset split.

    """

    # NOTE: Keep the public API name for training and ONNX export.
    if TEMPORAL_STAGES != ("t0",) or USE_COMMON_VALID_MASK:
        raise ValueError("This dataset requires T0-only observation validity.")

    all_pairs = {
        split: []
        for split in SPLITS
    }

    event_splits = defaultdict(set)

    for split in SPLITS:

        directory = INPUT_SPLIT_DIRS[split]

        if not directory.is_dir():

            raise FileNotFoundError(directory)

        events = defaultdict(
            lambda: defaultdict(list)
        )

        files = sorted(
            path
            for path in directory.rglob("*")
            if path.is_file()
            and path.suffix.lower()
            in SUPPORTED_EXTENSIONS
        )

        for path in files:

            match = FILENAME_PATTERN.fullmatch(
                path.stem
            )

            if match is None:

                # NOTE: Exclude unused temporal stages.

                if re.search(
                    r"(?:^|_)(pre|t[1-9]\d*)(?:_|$)",
                    path.stem,
                    flags=re.IGNORECASE,
                ):

                    continue

                raise ValueError(
                    f"Unrecognized filename: {path}"
                )

            event_id = normalize_event_id(
                match.group("event_id")
            )

            stage = match.group(
                "stage"
            ).lower()

            if stage not in TEMPORAL_STAGES:

                continue

            events[event_id][stage].append(
                path
            )

            event_splits[event_id].add(
                split
            )

        # %% Discover one observation per configured stage

        for event_id, stages in sorted(events.items()):

            counts = {
                stage: len(stages.get(stage, []))
                for stage in TEMPORAL_STAGES
            }

            if any(count != 1 for count in counts.values()):
                raise ValueError(
                    f"Invalid T0 inventory: {event_id}, {split}. "
                    f"Required stages: {counts}"
                )

            all_pairs[split].append({
                "event_id": event_id,
                "split": split,
                "t0_path": stages["t0"][0],
            })

        if not all_pairs[split]:

            raise RuntimeError(
                f"No matched events in {split}"
            )

        print(
            f"[OK] {split}: "
            f"{len(all_pairs[split]):,} matched events"
        )

    # note: Prevent event leakage across splits.

    leakage = {
        event_id: splits
        for event_id, splits in event_splits.items()
        if len(splits) > 1
    }

    if leakage:

        raise RuntimeError(
            f"Fire event leakage detected: {leakage}"
        )

    print("[OK] No fire event leakage.")

    return all_pairs


# %% 05. Original vector reference management

class ReferenceStore:
    """
    Manage original MTBS fire perimeter geometries.

    Parameters
    ----------
    required_event_ids : set[str] or None
        Event identifiers required by imagery.
    """

    def __init__(
        self,
        required_event_ids: set[str] | None = None,
    ) -> None:

        validate_reference()

        print(
            f"[INFO] Reading reference:\n"
            f"{REFERENCE_URI}"
        )

        gdf = gpd.read_file(
            REFERENCE_URI
        )

        if gdf.empty:

            raise ValueError(
                "Original reference dataset is empty."
            )

        if gdf.crs is None:

            raise ValueError(
                "Original reference has no CRS."
            )

        if REFERENCE_ID_FIELD not in gdf.columns:

            raise KeyError(
                f"Reference ID field not found: "
                f"{REFERENCE_ID_FIELD}\n"
                f"Available fields: "
                f"{gdf.columns.tolist()}"
            )

        self.source_crs = CRS.from_user_input(
            gdf.crs
        )

        print(
            f"[INFO] Reference features: "
            f"{len(gdf):,}"
        )

        print(
            f"[INFO] Reference CRS: "
            f"{self.source_crs.to_string()}"
        )

        if required_event_ids is not None:

            required_event_ids = {
                normalize_event_id(value)
                for value in required_event_ids
            }

        self.original_geometries = {}

        self.invalid_event_ids = set()

        self._projected_cache = {}

        self._area_cache = {}

        grouped_geometries = defaultdict(list)

        # %% Group original polygons by event

        for event_value, geometry in zip(
            gdf[REFERENCE_ID_FIELD],
            gdf.geometry,
        ):

            if pd.isna(event_value):

                continue

            event_id = normalize_event_id(
                event_value
            )

            if (
                required_event_ids is not None
                and event_id not in required_event_ids
            ):

                continue

            geometry = self._validate_geometry(
                geometry,
                event_id,
            )

            grouped_geometries[event_id].append(
                geometry
            )

        # %% Store event geometries

        for event_id, geometries in (
            grouped_geometries.items()
        ):

            # IMPORTANT: Preserve invalid events in
            #            the reference inventory.

            if any(
                geometry is None
                for geometry in geometries
            ):

                self.original_geometries[
                    event_id
                ] = None

                self.invalid_event_ids.add(
                    event_id
                )

                continue

            # NOTE: Preserve the exact original geometry
            #       when there is one record per event.

            if len(geometries) == 1:

                geometry = geometries[0]

            else:

                geometry = unary_union(
                    geometries
                )

            geometry = self._validate_geometry(
                geometry,
                event_id,
            )

            self.original_geometries[
                event_id
            ] = geometry

            if geometry is None:

                self.invalid_event_ids.add(
                    event_id
                )

        if not self.original_geometries:

            raise ValueError(
                "No matching reference geometries found."
            )

        if required_event_ids is not None:

            self.validate_events(
                required_event_ids
            )

        print(
            f"[OK] Matched reference events: "
            f"{len(self.original_geometries):,}"
        )

        print(
            f"[INFO] Invalid reference events: "
            f"{len(self.invalid_event_ids):,}"
        )

        print(
            f"[INFO] Usable reference events: "
            f"{len(self.original_geometries) - len(self.invalid_event_ids):,}"
        )

        if self.invalid_event_ids:

            print(
                "[INFO] Invalid reference event IDs:"
            )

            for event_id in sorted(
                self.invalid_event_ids
            ):

                print(f"  {event_id}")


    # %% 05.1 Validate geometry

    @staticmethod
    def _validate_geometry(
        geometry,
        event_id: str,
    ):
        """
        Verify reference geometry validity.

        Returns
        -------
        Shapely geometry or None
            Valid geometry, or None when an invalid
            geometry is treated as NoData.

        """

        if geometry is None or geometry.is_empty:

            if INVALID_GEOMETRY_AS_NODATA:

                print(
                    f"[WARNING] Empty reference "
                    f"treated as NoData: {event_id}"
                )

                return None

            raise ValueError(
                f"Missing or empty geometry: "
                f"{event_id}"
            )

        if not geometry.is_valid:

            if REPAIR_INVALID_GEOMETRIES:

                from shapely.validation import make_valid

                print(
                    f"[WARNING] Repairing geometry: "
                    f"{event_id}"
                )

                geometry = make_valid(
                    geometry
                )

                # NOTE: Geometry repair may return
                #       a GeometryCollection.

                def collect_polygons(geom):

                    if isinstance(geom, Polygon):

                        return [geom]

                    if isinstance(geom, MultiPolygon):

                        return list(geom.geoms)

                    if hasattr(geom, "geoms"):

                        polygons = []

                        for part in geom.geoms:

                            polygons.extend(
                                collect_polygons(part)
                            )

                        return polygons

                    return []

                polygons = collect_polygons(
                    geometry
                )

                geometry = (
                    unary_union(polygons)
                    if polygons
                    else None
                )

            elif INVALID_GEOMETRY_AS_NODATA:

                print(
                    f"[WARNING] Invalid geometry "
                    f"treated as NoData: {event_id}"
                )

                return None

            else:

                raise ValueError(
                    f"Invalid reference geometry: "
                    f"{event_id}"
                )

        invalid = (
            geometry is None
            or geometry.is_empty
            or not geometry.is_valid
            or geometry.geom_type not in (
                "Polygon",
                "MultiPolygon",
            )
        )

        if invalid:

            if INVALID_GEOMETRY_AS_NODATA:

                print(
                    f"[WARNING] Unusable polygon "
                    f"treated as NoData: {event_id}"
                )

                return None

            raise ValueError(
                f"Invalid polygon reference: "
                f"{event_id}"
            )

        return geometry


    # %% 05.2 Validate event matching

    def validate_events(
        self,
        event_ids: set[str],
    ) -> None:
        """
        Verify every image event has a matching record.

        NOTE: Invalid geometries remain matched records.
        """

        normalized_ids = {

            normalize_event_id(value)

            for value in event_ids

        }

        missing = (
            normalized_ids
            - set(self.original_geometries)
        )

        if missing:

            raise KeyError(
                f"{len(missing):,} events have "
                f"no matching reference record.\n"
                f"Examples: {sorted(missing)[:20]}"
            )

        print(
            f"[OK] All {len(normalized_ids):,} "
            f"events match original references."
        )


    # %% 05.3 Retrieve original geometry

    def get_original_geometry(
        self,
        event_id: str,
    ):
        """
        Return original geometry in source CRS.

        Returns None for invalid reference geometries.
        """

        event_id = normalize_event_id(
            event_id
        )

        if event_id not in self.original_geometries:

            raise KeyError(
                f"Reference not found: {event_id}"
            )

        return self.original_geometries[
            event_id
        ]


    # %% 05.4 Reproject geometry

    def get_geometry(
        self,
        event_id: str,
        target_crs,
    ):
        """
        Reproject original geometry to requested CRS.

        """

        event_id = normalize_event_id(
            event_id
        )

        geometry = self.get_original_geometry(
            event_id
        )

        if geometry is None:

            return None

        target_crs = CRS.from_user_input(
            target_crs
        )

        cache_key = (
            event_id,
            target_crs.to_wkt(),
        )

        if cache_key in self._projected_cache:

            return self._projected_cache[
                cache_key
            ]

        if self.source_crs != target_crs:

            transformer = Transformer.from_crs(
                self.source_crs,
                target_crs,
                always_xy=True,
            )

            geometry = transform(
                transformer.transform,
                geometry,
            )

        geometry = self._validate_geometry(
            geometry,
            event_id,
        )

        self._projected_cache[
            cache_key
        ] = geometry

        return geometry


    # %% 05.5 Calculate original fire area

    def get_area_acres(
        self,
        event_id: str,
    ) -> float:
        """
        Calculate original fire perimeter area.

        Returns
        -------
        float
            Area in acres, or NaN for invalid geometry.
        """

        event_id = normalize_event_id(
            event_id
        )

        if event_id in self._area_cache:

            return self._area_cache[
                event_id
            ]

        geometry = self.get_geometry(
            event_id,
            AREA_CRS,
        )

        if geometry is None:

            area_acres = float("nan")

        else:

            area_acres = (
                float(geometry.area)
                / SQUARE_METRES_PER_ACRE
            )

        self._area_cache[
            event_id
        ] = area_acres

        return area_acres


# %% 06. Validate raster configuration

def validate_pair(
    t0: rasterio.io.DatasetReader,
    other_observation: rasterio.io.DatasetReader | None = None,
) -> None:
    """
    Verify T0 spectral and spatial configuration.

    """

    expected_bands = (
        *SPECTRAL_BANDS,
        "SCL",
    )

    if other_observation is not None:
        raise ValueError("Only a single T0 observation is supported.")

    src = t0

    if src.count != EXPECTED_TOTAL_BANDS:

        raise ValueError(
            f"Unexpected band count: "
            f"{src.count}, {src.name}"
        )

    descriptions = tuple(

        str(value or "").strip().lower()

        for value in src.descriptions[
            :SCL_BAND_INDEX
        ]

    )

    if descriptions != tuple(
        value.lower()
        for value in expected_bands
    ):

        raise ValueError(
            f"Unexpected band ordering: "
            f"{src.name}\n"
            f"Found: {descriptions}"
        )

    if not np.allclose(
        src.res,
        (SPATIAL_RESOLUTION_M,) * 2,
        rtol=0,
        atol=1e-6,
    ):

        raise ValueError(
            f"Unexpected resolution: "
            f"{src.res}, {src.name}"
        )

    if src.crs is None or not src.crs.is_projected:

        raise ValueError(
            f"Projected CRS required: "
            f"{src.name}"
        )

    if not np.isclose(
        src.crs.linear_units_factor[1],
        1.0,
    ):

        raise ValueError(
            f"Expected metre-based CRS: "
            f"{src.name}"
        )

    # NOTE: Expect north-up imagery.

    if not (
        np.isclose(src.transform.b, 0.0)
        and np.isclose(src.transform.d, 0.0)
        and src.transform.a > 0
        and src.transform.e < 0
    ):

        raise ValueError(
            f"Unexpected raster orientation: "
            f"{src.name}"
        )


# %% 07. Build lightweight patch index

def build_patch_index(
    pairs: list[dict],
    reference_store: ReferenceStore | None = None,
) -> list[dict]:
    """
    Generate spatial patch coordinates.

    NOTE: All fire events remain in the inventory,
          including events with invalid geometries.

    NOTE: No physical patches are generated.
    """

    if PATCH_STRIDE != PATCH_SIZE:

        raise ValueError(
            "Nonoverlapping patches are required."
        )

    if reference_store is None:

        reference_store = ReferenceStore(
            required_event_ids={
                pair["event_id"]
                for pair in pairs
            }
        )

    records = []

    for pair in tqdm(
        pairs,
        desc="Building patch index",
        unit="event",
    ):

        event_id = pair[
            "event_id"
        ]

        with rasterio.open(
            pair["t0_path"]
        ) as t0:

            validate_pair(t0)

            width = t0.width

            height = t0.height

            raster_crs = t0.crs.to_wkt()

            geometry = reference_store.get_geometry(
                event_id,
                t0.crs,
            )

            # %% Invalid reference handling

            if geometry is None:

                reference_coverage = float("nan")

                reference_valid = False

                reference_status = "invalid_geometry"

            else:

                footprint = box(
                    *t0.bounds
                )

                intersection = geometry.intersection(
                    footprint
                )

                if (
                    intersection.is_empty
                    or intersection.area <= 0
                ):

                    raise ValueError(
                        f"Reference does not overlap "
                        f"imagery: {event_id}"
                    )

                reference_coverage = (
                    intersection.area
                    / geometry.area
                )

                reference_valid = True

                reference_status = "valid"

                if reference_coverage < 0.999:

                    print(
                        f"[WARNING] Partial reference "
                        f"coverage: {event_id}, "
                        f"{reference_coverage:.2%}"
                    )

        fire_area_acres = (
            reference_store.get_area_acres(
                event_id
            )
        )

        # IMPORTANT: Do not access .wkb when geometry
        #            is None.

        reference_wkb = (
            geometry.wkb
            if geometry is not None
            else None
        )

        # %% Generate spatial patch windows

        for row in range(
            0,
            height,
            PATCH_STRIDE,
        ):

            for col in range(
                0,
                width,
                PATCH_STRIDE,
            ):

                records.append({

                    **pair,

                    "row": row,

                    "col": col,

                    "height": min(
                        PATCH_SIZE,
                        height - row,
                    ),

                    "width": min(
                        PATCH_SIZE,
                        width - col,
                    ),

                    "patch_id": (
                        f"{event_id}_"
                        f"r{row:05d}_"
                        f"c{col:05d}"
                    ),

                    "fire_area_acres": (
                        fire_area_acres
                    ),

                    "reference_coverage": (
                        reference_coverage
                    ),

                    "reference_valid": (
                        reference_valid
                    ),

                    "reference_status": (
                        reference_status
                    ),

                    "reference_crs": raster_crs,

                    "reference_wkb": reference_wkb,

                })

    return records


# %% 08. Read spectral observations

def read_observation(
    src: rasterio.io.DatasetReader,
    window: Window,
    read_spectral: bool = True,
) -> tuple[np.ndarray | None, np.ndarray]:
    """
    Read spectral observations and validity masks.

    Returns
    -------
    image : np.ndarray or None
        Spectral data [C, H, W].

    valid : np.ndarray
        Boolean observation validity [H, W].

    """

    # %% Read observation quality

    scl = src.read(

        SCL_BAND_INDEX,

        window=window,

        masked=True,

    )

    valid = (

        ~np.ma.getmaskarray(scl)

        & np.isfinite(scl.data)

        & np.isin(
            scl.data,
            VALID_SCL_CLASSES,
        )

    )

    # %% Read spectral values

    spectral = src.read(

        indexes=SPECTRAL_BAND_INDICES,

        window=window,

        masked=True,

        out_dtype="float32",

    )

    image = spectral.filled(
        0.0
    )

    spectral_valid = (

        ~np.ma.getmaskarray(
            spectral
        ).any(axis=0)

        & np.isfinite(
            image
        ).all(axis=0)

    )

    valid &= spectral_valid

    image[:, ~valid] = 0.0

    # NOTE: Quality-only callers may discard validated spectral values.

    if not read_spectral:

        image = None

    return image, valid


# %% 09. Rasterize original reference geometry

def rasterize_reference(
    geometry,
    src: rasterio.io.DatasetReader,
    window: Window,
) -> np.ndarray:
    """
    Generate binary reference labels for one window.

    """

    out_shape = (
        int(window.height),
        int(window.width),
    )

    # %% Invalid reference

    if geometry is None:

        return np.full(

            out_shape,

            IGNORE_LABEL,

            dtype=np.uint8,

        )

    # %% Valid reference

    window_transform = src.window_transform(
        window
    )

    window_geometry = box(
        *src.window_bounds(window)
    )

    if not geometry.intersects(
        window_geometry
    ):

        return np.full(

            out_shape,

            UNBURNED_LABEL,

            dtype=np.uint8,

        )

    label = rasterize(

        shapes=[
            (geometry, BURNED_LABEL)
        ],

        out_shape=out_shape,

        transform=window_transform,

        fill=UNBURNED_LABEL,

        all_touched=RASTERIZE_ALL_TOUCHED,

        dtype="uint8",

    )

    return label


# %% 10. Reflectance normalization

def normalize_reflectance(
    image: np.ndarray,
) -> np.ndarray:
    """
    Convert spectral values to normalized reflectance.
    
    """

    image = image.astype(
        np.float32,
        copy=False,
    )

    image = image / REFLECTANCE_SCALE

    image = np.clip(

        image,

        REFLECTANCE_MIN,

        REFLECTANCE_MAX,

    )

    return image.astype(
        np.float32,
        copy=False,
    )


# %% 11. Pad spatial boundaries

def pad_array(
    array: np.ndarray,
    fill_value: float = 0,
) -> np.ndarray:
    """
    Pad edge windows to fixed input dimensions.

    Supported shapes:
        [H, W]
        [C, H, W]

    """

    height, width = array.shape[-2:]

    pad_h = PATCH_SIZE - height

    pad_w = PATCH_SIZE - width

    if pad_h < 0 or pad_w < 0:

        raise ValueError(
            "Array exceeds configured patch size."
        )

    padding = [

        (0, 0)

        for _ in range(array.ndim)

    ]

    padding[-2] = (0, pad_h)

    padding[-1] = (0, pad_w)

    return np.pad(

        array,

        padding,

        mode="constant",

        constant_values=fill_value,

    )


# %% 12. Synchronized spatial augmentation

def augment_sample(
    image: np.ndarray,
    label: np.ndarray,
    valid: np.ndarray,
) -> tuple:
    """
    Apply identical transformations to imagery,
    labels and validity masks.
    """

    arrays = [
        image,
        label,
        valid,
    ]

    # %% Horizontal flip

    if np.random.random() < FLIP_PROBABILITY:

        arrays = [

            np.flip(array, axis=-1)

            for array in arrays

        ]

    # %% Vertical flip

    if np.random.random() < FLIP_PROBABILITY:

        arrays = [

            np.flip(array, axis=-2)

            for array in arrays

        ]

    # %% Spatial rotation

    if np.random.random() < ROTATION_PROBABILITY:

        k = np.random.randint(
            1,
            4,
        )

        arrays = [

            np.rot90(
                array,
                k=k,
                axes=(-2, -1),
            )

            for array in arrays

        ]

    return tuple(

        np.ascontiguousarray(array)

        for array in arrays

    )


# %% 13. PyTorch Dataset

class FireDataset(Dataset):
    """
    On-demand Sentinel-2 fire segmentation dataset.

    Parameters
    ----------
    patch_index : list[dict]
        Spatial patch metadata.

    experiment : str
        T0: a single post-containment observation.

    split : str
        A configured logical split name.

    include_invalid_references : bool
        Retain invalid reference samples when True.

    """

    def __init__(
        self,
        patch_index: list[dict],
        experiment: str,
        split: str,
        include_invalid_references: bool = False,
    ) -> None:

        if experiment != "T0" or experiment not in EXPERIMENTS:

            raise ValueError(
                f"Unknown experiment: {experiment}"
            )

        if split not in SPLITS:

            raise ValueError(
                f"Unknown split: {split}"
            )

        if not patch_index:

            raise ValueError(
                f"Empty patch inventory: {split}"
            )

        if any(
            record["split"] != split
            for record in patch_index
        ):

            raise ValueError(
                "Patch index contains inconsistent splits."
            )

        self.experiment = experiment

        self.split = split

        self.in_channels = EXPERIMENTS[
            experiment
        ]["in_channels"]

        self.augment = (
            split == "train"
            and USE_AUGMENTATION
        )

        self.include_invalid_references = (
            include_invalid_references
        )

        self._reference_geometries = {}

        self.inventory_patch_index = []

        self.patch_index = []

        self.invalid_patch_count = 0

        self.invalid_event_ids = set()

        # %% Prepare inventory and active dataset

        for record in patch_index:

            event_id = record[
                "event_id"
            ]

            reference_valid = record[
                "reference_valid"
            ]

            # Store one geometry per event.

            if event_id not in self._reference_geometries:

                reference_wkb = record[
                    "reference_wkb"
                ]

                self._reference_geometries[
                    event_id
                ] = (

                    wkb.loads(reference_wkb)

                    if reference_wkb is not None

                    else None

                )

            # Remove WKB from repeated patch metadata.

            metadata = {

                key: value

                for key, value in record.items()

                if key != "reference_wkb"

            }

            # IMPORTANT: Preserve complete inventory.

            self.inventory_patch_index.append(
                metadata
            )

            if not reference_valid:

                self.invalid_patch_count += 1

                self.invalid_event_ids.add(
                    event_id
                )

                if not include_invalid_references:

                    continue

            # Active training or evaluation patch.

            self.patch_index.append(
                metadata
            )

        if not self.patch_index:

            raise ValueError(
                f"No active patches in {split}"
            )

        self._raster_cache = OrderedDict()

        self._cache_pid = None

        print(
            f"[INFO] {split}: "
            f"{len(self.inventory_patch_index):,} "
            f"inventory patches"
        )

        print(
            f"[INFO] {split}: "
            f"{len(self.patch_index):,} "
            f"active patches"
        )

        if self.invalid_patch_count:

            print(
                f"[INFO] {split}: "
                f"{self.invalid_patch_count:,} "
                f"NoData reference patches from "
                f"{len(self.invalid_event_ids)} events"
            )


    # %% 13.1 Dataset length

    def __len__(self) -> int:

        return len(
            self.patch_index
        )


    # %% 13.2 Raster handle management

    def _get_raster(
        self,
        path: Path,
    ) -> rasterio.io.DatasetReader:
        """Retrieve worker-local raster handles."""

        current_pid = os.getpid()

        if self._cache_pid != current_pid:

            self.close()

            self._cache_pid = current_pid

        key = str(path)

        if key in self._raster_cache:

            self._raster_cache.move_to_end(
                key
            )

            return self._raster_cache[
                key
            ]

        src = rasterio.open(
            path
        )

        self._raster_cache[
            key
        ] = src

        while (
            len(self._raster_cache)
            > max(2, RASTER_CACHE_SIZE)
        ):

            _, old_src = (
                self._raster_cache.popitem(
                    last=False
                )
            )

            old_src.close()

        return src


    # %% 13.3 Release raster handles

    def close(self) -> None:

        for src in self._raster_cache.values():

            src.close()

        self._raster_cache.clear()


    def __getstate__(self) -> dict:
        """Prevent GDAL handles from being serialized."""

        state = self.__dict__.copy()

        state["_raster_cache"] = OrderedDict()

        state["_cache_pid"] = None

        return state


    # %% 13.4 Retrieve reference geometry

    def get_reference_geometry(
        self,
        event_id: str,
    ):
        """
        Return original geometry projected to image CRS.

        Returns None for invalid reference geometries.
        """

        return self._reference_geometries[
            normalize_event_id(event_id)
        ]


    # %% 13.5 Generate invalid reference sample

    def _empty_sample(
        self,
        record: dict,
    ) -> dict:
        """
        Return a fully masked sample.
        
        """

        image = np.zeros(

            (
                self.in_channels,
                PATCH_SIZE,
                PATCH_SIZE,
            ),

            dtype=np.float32,

        )

        label = np.zeros(

            (
                1,
                PATCH_SIZE,
                PATCH_SIZE,
            ),

            dtype=np.float32,

        )

        valid = np.zeros(

            (
                1,
                PATCH_SIZE,
                PATCH_SIZE,
            ),

            dtype=bool,

        )

        return {

            "image": torch.from_numpy(image),

            "label": torch.from_numpy(label),

            "valid_mask": torch.from_numpy(valid),

            "patch_id": record["patch_id"],

            "event_id": record["event_id"],

            "row": record["row"],

            "col": record["col"],

            "height": record["height"],

            "width": record["width"],

            "fire_area_acres": float("nan"),

            "reference_valid": False,

        }


    # %% 13.6 Retrieve individual sample

    def __getitem__(
        self,
        index: int,
    ) -> dict:
        """
        Load one Sentinel-2 spatial patch.

        Returns
        -------
        dict
            image:
                Float32 [C, 256, 256].

            label:
                Float32 [1, 256, 256].

            valid_mask:
                Boolean [1, 256, 256].

            reference_valid:
                Reference geometry validity.

            fire_area_acres:
                Original vector fire area.
        """

        record = self.patch_index[
            index
        ]

        event_id = record[
            "event_id"
        ]

        geometry = self.get_reference_geometry(
            event_id
        )

        # IMPORTANT: Invalid reference event is NoData.

        if geometry is None:

            return self._empty_sample(
                record
            )

        window = Window(

            col_off=record["col"],

            row_off=record["row"],

            width=record["width"],

            height=record["height"],

        )

        # %% Read the T0 observation

        t0 = self._get_raster(record["t0_path"])

        x_t0, valid_t0 = read_observation(
            t0,
            window,
            read_spectral=True,
        )

        valid = valid_t0.copy()

        # %% Generate original SHP derived labels

        reference_label = rasterize_reference(

            geometry=geometry,

            src=t0,

            window=window,

        )

        valid &= (
            reference_label != IGNORE_LABEL
        )

        # %% Normalize spectral observations

        image = normalize_reflectance(x_t0)

        # %% Apply observation validity

        image[:, ~valid] = 0.0

        label = np.where(

            valid,

            reference_label,

            UNBURNED_LABEL,

        ).astype(
            np.float32
        )


        # %% Pad edge windows

        image = pad_array(

            image,

            fill_value=0.0,

        )

        label = pad_array(

            label,

            fill_value=0.0,

        )

        valid = pad_array(

            valid,

            fill_value=False,

        )

        # %% Apply training augmentation

        if self.augment:

            image, label, valid = augment_sample(

                image,

                label,

                valid,

            )

        # %% Convert to PyTorch tensors

        image_tensor = torch.from_numpy(

            np.ascontiguousarray(

                image,

                dtype=np.float32,

            )

        )

        label_tensor = torch.from_numpy(

            np.ascontiguousarray(

                label[None, ...],

                dtype=np.float32,

            )

        )

        valid_tensor = torch.from_numpy(

            np.ascontiguousarray(

                valid[None, ...],

                dtype=bool,

            )

        )

        if image_tensor.shape[0] != self.in_channels:

            raise RuntimeError(
                f"Unexpected input channels: "
                f"{record['patch_id']}"
            )

        return {

            "image": image_tensor,

            "label": label_tensor,

            "valid_mask": valid_tensor,

            "patch_id": record["patch_id"],

            "event_id": event_id,

            "row": record["row"],

            "col": record["col"],

            "height": record["height"],

            "width": record["width"],

            "fire_area_acres": record[
                "fire_area_acres"
            ],

            "reference_valid": True,

        }


# %% 14. DataLoader worker initialization

def seed_worker(
    worker_id: int,
) -> None:
    """Initialize reproducible worker random states."""

    worker_seed = (
        torch.initial_seed() % 2**32
    )

    np.random.seed(
        worker_seed
    )

    random.seed(
        worker_seed
    )

    torch.set_num_threads(1)


# %% 15. Prepare common dataset inventory

def prepare_dataset_indices() -> tuple:
    """
    Discover fire events and construct patch indices.

    Returns
    -------
    pairs : dict
        Matched fire events by split.

    indices : dict
        Complete patch inventory by split.

    references : ReferenceStore
        Original vector reference information.
    """

    validate_settings()

    pairs = discover_pairs()

    required_event_ids = {

        pair["event_id"]

        for split in SPLITS

        for pair in pairs[split]

    }

    references = ReferenceStore(

        required_event_ids=required_event_ids,

    )

    indices = {

        split: build_patch_index(

            pairs[split],

            reference_store=references,

        )

        for split in SPLITS

    }

    return pairs, indices, references


# %% 16. Create PyTorch DataLoaders

def create_dataloaders(
    experiment: str,
    num_workers: int = NUM_WORKERS,
    batch_size: int = BATCH_SIZE,
    indices: dict | None = None,
) -> dict[str, DataLoader]:
    """
    Create DataLoaders only for configured splits.
    """

    if experiment not in EXPERIMENTS:

        raise ValueError(
            f"Unknown experiment: {experiment}"
        )

    if indices is None:

        _, indices, _ = prepare_dataset_indices()

    loaders = {}

    for split in SPLITS:

        dataset = FireDataset(

            patch_index=indices[split],

            experiment=experiment,

            split=split,

            include_invalid_references=False,

        )

        generator = torch.Generator()

        generator.manual_seed(
            RANDOM_SEED
        )

        loader_options = {

            "dataset": dataset,

            "batch_size": batch_size,

            "shuffle": split == "train",

            "num_workers": num_workers,

            "pin_memory": (

                PIN_MEMORY

                and torch.cuda.is_available()

            ),

            "drop_last": False,

            "worker_init_fn": seed_worker,

            "generator": generator,

        }

        if num_workers > 0:

            loader_options.update({

                "persistent_workers": (
                    PERSISTENT_WORKERS
                ),

                "prefetch_factor": (
                    PREFETCH_FACTOR
                ),

                "multiprocessing_context": "spawn",

            })

        loaders[split] = DataLoader(
            **loader_options
        )

        print(
            f"[OK] {split}: "
            f"{len(dataset):,} active patches, "
            f"{len(loaders[split]):,} batches"
        )

    return loaders


# %% 17. Export complete patch inventory

def export_patch_index(
    loaders: dict[str, DataLoader],
) -> None:
    """
    Export complete inventory and active patch summary.

    """

    INSPECTION_DIR.mkdir(

        parents=True,

        exist_ok=True,

    )

    inventory_records = []

    active_records = []

    for loader in loaders.values():

        inventory_records.extend(
            loader.dataset.inventory_patch_index
        )

        active_records.extend(
            loader.dataset.patch_index
        )

    inventory_df = pd.DataFrame(
        inventory_records
    )

    active_df = pd.DataFrame(
        active_records
    )

    # %% Complete inventory

    inventory_df.to_csv(

        INSPECTION_DIR
        / "online_patch_index.csv",

        index=False,

        encoding="utf-8",

    )

    # %% Active patch inventory

    active_df.to_csv(

        INSPECTION_DIR
        / "active_patch_index.csv",

        index=False,

        encoding="utf-8",

    )

    # %% Event reference summary

    event_summary = inventory_df[

        [

            "event_id",

            "split",

            "fire_area_acres",

            "reference_coverage",

            "reference_valid",

            "reference_status",

            "t0_path",


        ]

    ].drop_duplicates(

        subset=["event_id"]

    )

    event_summary.to_csv(

        INSPECTION_DIR
        / "reference_event_summary.csv",

        index=False,

        encoding="utf-8",

    )

    # %% Invalid reference inventory

    invalid_events = event_summary[

        ~event_summary["reference_valid"]

    ]

    invalid_events.to_csv(

        INSPECTION_DIR
        / "invalid_reference_events.csv",

        index=False,

        encoding="utf-8",

    )

    # %% Dataset summary

    summary_records = []

    for split in SPLITS:

        full_split = inventory_df[

            inventory_df["split"] == split

        ]

        active_split = active_df[

            active_df["split"] == split

        ]

        invalid_split = full_split[

            ~full_split["reference_valid"]

        ]

        summary_records.append({

            "split": split,

            "inventory_events": (
                full_split["event_id"].nunique()
            ),

            "usable_events": (
                active_split["event_id"].nunique()
            ),

            "invalid_reference_events": (
                invalid_split["event_id"].nunique()
            ),

            "inventory_patches": len(
                full_split
            ),

            "active_patches": len(
                active_split
            ),

            "invalid_reference_patches": len(
                invalid_split
            ),

        })

    summary = pd.DataFrame(
        summary_records
    )

    summary.to_csv(

        INSPECTION_DIR
        / "online_patch_summary.csv",

        index=False,

        encoding="utf-8",

    )

    print(
        "\n[DATASET INVENTORY SUMMARY]"
    )

    print(
        summary.to_string(index=False)
    )

    print(
        "\n[OK] Complete and active "
        "patch inventories exported."
    )


# %% 18. Export reference alignment diagnostics

def export_reference_check(
    pair: dict,
    reference_store: ReferenceStore,
) -> None:
    """
    Export representative reference alignment diagnostics.

    Outputs
    -------
    GeoTIFF:
        Correctly rasterized original reference.

    GeoPackage:
        Original reference in image CRS.

    PNG:
        Sentinel-2 false color composite with original
        and rasterized reference boundaries.

    """

    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    from matplotlib.lines import Line2D

    from rasterio.plot import plotting_extent

    event_id = pair[
        "event_id"
    ]

    split = pair[
        "split"
    ]

    output_dir = (
        REFERENCE_CHECK_DIR
        / split
    )

    output_dir.mkdir(

        parents=True,

        exist_ok=True,

    )

    with rasterio.open(
        pair["t0_path"]
    ) as src:

        geometry = reference_store.get_geometry(

            event_id,

            src.crs,

        )

        # IMPORTANT: Do not rasterize or export
        #            invalid vector geometries.

        if geometry is None:

            print(
                f"[SKIP] Invalid reference: "
                f"{event_id}"
            )

            return

        window = Window(

            0,

            0,

            src.width,

            src.height,

        )

        label = rasterize_reference(

            geometry=geometry,

            src=src,

            window=window,

        )

        # %% Export reference GeoTIFF

        profile = {

            "driver": "GTiff",

            "height": src.height,

            "width": src.width,

            "count": 1,

            "dtype": "uint8",

            "crs": src.crs,

            "transform": src.transform,

            "nodata": IGNORE_LABEL,

            "compress": "deflate",

        }

        output_tif = (

            output_dir

            / f"{event_id}_reference_label.tif"

        )

        with rasterio.open(

            output_tif,

            "w",

            **profile,

        ) as dst:

            dst.write(
                label,
                1,
            )

            dst.set_band_description(

                1,

                "Original SHP reference",

            )

        # %% Export original vector geometry

        reference_gdf = gpd.GeoDataFrame(

            {

                "event_id": [event_id],

                "area_acres": [

                    reference_store.get_area_acres(
                        event_id
                    )

                ],

            },

            geometry=[geometry],

            crs=src.crs,

        )

        reference_gdf["event_id"] = reference_gdf["event_id"].astype(object)

        reference_gdf.to_file(

            output_dir
            / f"{event_id}_reference.gpkg",

            driver="GPKG",

            layer="reference",

            mode="w",

        )

        # %% Vectorize rasterized reference

        raster_polygons = [

            shape(geometry_mapping)

            for geometry_mapping, value in shapes(

                label,

                mask=(
                    label == BURNED_LABEL
                ),

                transform=src.transform,

                connectivity=4,

            )

            if value == BURNED_LABEL

        ]

        raster_gdf = gpd.GeoDataFrame(

            geometry=raster_polygons,

            crs=src.crs,

        )

        # %% Generate Sentinel-2 false color composite

        # Red   = B12 (SWIR2)
        # Green = B8  (NIR)
        # Blue  = B4  (Red)

        rgb = src.read(

            [10, 7, 3],

            masked=True,

            out_dtype="float32",

        ).filled(
            np.nan
        )

        rgb = np.moveaxis(

            rgb,

            0,

            -1,

        )

        stretched = np.zeros_like(

            rgb,

            dtype=np.float32,

        )

        for channel in range(3):

            band = rgb[..., channel]

            finite = np.isfinite(
                band
            )

            if finite.any():

                lower, upper = np.percentile(

                    band[finite],

                    [2, 98],

                )

                if upper > lower:

                    stretched[..., channel] = np.clip(

                        (band - lower)
                        / (upper - lower),

                        0,

                        1,

                    )

        stretched = np.nan_to_num(

            stretched,

            nan=0.0,

        )

        # %% Generate alignment plot

        fig, ax = plt.subplots(

            figsize=(10, 8),

        )

        ax.imshow(

            stretched,

            extent=plotting_extent(src),

            origin="upper",

        )

        reference_gdf.boundary.plot(

            ax=ax,

            color="cyan",

            linewidth=1.5,

        )

        if not raster_gdf.empty:

            raster_gdf.boundary.plot(

                ax=ax,

                color="yellow",

                linewidth=0.7,

            )

        ax.legend(

            handles=[

                Line2D(

                    [0], [0],

                    color="cyan",

                    linewidth=1.5,

                    label="Original SHP",

                ),

                Line2D(

                    [0], [0],

                    color="yellow",

                    linewidth=0.7,

                    label="Rasterized reference",

                ),

            ],

            loc="upper right",

        )

        ax.set_xlim(

            src.bounds.left,

            src.bounds.right,

        )

        ax.set_ylim(

            src.bounds.bottom,

            src.bounds.top,

        )

        ax.set_title(

            f"{split.upper()} | {event_id}\n"

            f"Original reference alignment "

            f"({SPATIAL_RESOLUTION_M:g} m)"

        )

        ax.set_xlabel(
            "Easting (m)"
        )

        ax.set_ylabel(
            "Northing (m)"
        )

        ax.set_aspect(
            "equal"
        )

        ax.ticklabel_format(

            style="plain",

            useOffset=False,

        )

        fig.tight_layout()

        fig.savefig(

            output_dir
            / f"{event_id}_alignment.png",

            dpi=200,

            bbox_inches="tight",

        )

        plt.close(
            fig
        )

    print(
        f"[OK] Alignment diagnostics: "
        f"{event_id}"
    )


# %% 19. Inspect sample batch

def inspect_batch(
    batch: dict,
    experiment: str,
) -> None:
    """
    Verify sample tensor dimensions and values.
    """

    images = batch[
        "image"
    ]

    labels = batch[
        "label"
    ]

    valid = batch[
        "valid_mask"
    ]

    expected_channels = EXPERIMENTS[
        experiment
    ]["in_channels"]

    assert images.ndim == 4

    assert (
        images.shape[1]
        == expected_channels
    )

    assert (
        images.shape[-2:]
        == (PATCH_SIZE, PATCH_SIZE)
    )

    assert labels.shape == valid.shape

    assert labels.shape == (

        images.shape[0],

        1,

        PATCH_SIZE,

        PATCH_SIZE,

    )

    assert valid.dtype == torch.bool

    assert torch.isfinite(
        images
    ).all()

    assert torch.isfinite(
        labels
    ).all()

    assert (

        (labels == UNBURNED_LABEL)

        | (labels == BURNED_LABEL)

    ).all()

    assert (

        labels[~valid] == UNBURNED_LABEL

    ).all()

    valid_count = valid.sum().item()

    burned_count = (

        (labels == BURNED_LABEL)

        & valid

    ).sum().item()

    print(
        "\n[BATCH VERIFICATION]"
    )

    print(
        "Experiment:",
        experiment,
    )

    print(
        "Image shape:",
        tuple(images.shape),
    )

    print(
        "Label shape:",
        tuple(labels.shape),
    )

    print(
        "Mask shape:",
        tuple(valid.shape),
    )

    print(
        "Valid fraction:",
        valid.float().mean().item(),
    )

    print(
        "Burned fraction:",
        burned_count / max(valid_count, 1),
    )

    if valid_count > 0:

        valid_values = images[
            valid.expand_as(images)
        ]

        print(
            "Valid reflectance minimum:",
            valid_values.min().item(),
        )

        print(
            "Valid reflectance maximum:",
            valid_values.max().item(),
        )

        print(
            "Valid reflectance mean:",
            valid_values.mean().item(),
        )

    else:

        print(
            "[WARNING] No valid observations "
            "in this batch."
        )

    print(
        "[OK] Tensor verification passed."
    )


# %% 20. Verify T0 observation consistency

def verify_temporal_consistency(
    indices: dict,
) -> None:
    """
    Verify T0 inputs, reference labels, SCL masks and edge padding
    against direct window reads.
    """

    print("[INFO] T0 only: verifying direct observation validity.")
    for split in SPLITS:
        dataset = FireDataset(
            patch_index=indices[split],
            experiment="T0",
            split=split,
        )
        dataset.augment = False

        sample_indices = sorted({
            0, len(dataset) // 2, len(dataset) - 1
        })

        try:
            for index in sample_indices:
                record = dataset.patch_index[index]
                assert record["t0_path"] is not None
                sample = dataset[index]

                window = Window(
                    record["col"], record["row"],
                    record["width"], record["height"],
                )

                with rasterio.open(record["t0_path"]) as src:
                    x, valid = read_observation(src, window)
                    geometry = dataset.get_reference_geometry(
                        record["event_id"]
                    )
                    label = rasterize_reference(geometry, src, window)

                valid &= label != IGNORE_LABEL
                expected_mask = pad_array(valid, False)
                expected_label = pad_array(
                    np.where(valid, label, UNBURNED_LABEL).astype(np.float32),
                    0.0,
                )
                x = normalize_reflectance(x)
                x[:, ~valid] = 0.0
                expected_image = pad_array(x, 0.0)

                assert torch.equal(
                    sample["valid_mask"], torch.from_numpy(expected_mask[None])
                ), "T0 mask or padding mismatch."
                assert torch.equal(
                    sample["label"], torch.from_numpy(expected_label[None])
                ), "T0 reference mismatch."
                assert torch.equal(
                    sample["image"], torch.from_numpy(expected_image)
                ), "T0 spectral mismatch."
        finally:
            dataset.close()

        print(f"[OK] {split}: T0 observations and edge masking verified.")


# %% 21. Verify invalid reference handling

def verify_invalid_references(
    indices: dict,
) -> None:
    """
    Verify invalid references produce fully masked samples.

    """

    total_invalid_events = 0

    for split in SPLITS:

        invalid_records = [

            record

            for record in indices[split]

            if not record["reference_valid"]

        ]

        if not invalid_records:

            print(
                f"[OK] {split}: "
                "No invalid reference events."
            )

            continue

        # Select one representative patch per event.

        representative_records = {}

        for record in invalid_records:

            representative_records.setdefault(

                record["event_id"],

                record,

            )

        total_invalid_events += len(
            representative_records
        )

        for experiment in EXPERIMENTS:

            dataset = FireDataset(

                patch_index=list(
                    representative_records.values()
                ),

                experiment=experiment,

                split=split,

                include_invalid_references=True,

            )

            dataset.augment = False

            try:

                for index in range(
                    len(dataset)
                ):

                    sample = dataset[index]

                    assert not sample[
                        "reference_valid"
                    ]

                    assert not sample[
                        "valid_mask"
                    ].any().item()

                    assert (

                        sample["label"] == 0

                    ).all().item()

                    assert np.isnan(

                        sample["fire_area_acres"]

                    )

                    print(

                        f"[OK] {experiment} | "

                        f"{sample['event_id']} | "

                        "All pixels are NoData."

                    )

            finally:

                dataset.close()

    print(
        f"[OK] Invalid reference events verified: "
        f"{total_invalid_events}"
    )


# %% 22. Verify window rasterization consistency

def verify_window_rasterization(
    pair: dict,
    reference_store: ReferenceStore,
) -> None:
    """
    Compare whole scene rasterization with independent
    spatial window rasterization.

    """

    event_id = pair[
        "event_id"
    ]

    with rasterio.open(
        pair["t0_path"]
    ) as src:

        geometry = reference_store.get_geometry(

            event_id,

            src.crs,

        )

        if geometry is None:

            print(
                f"[SKIP] Invalid reference: "
                f"{event_id}"
            )

            return

        full_window = Window(

            0,

            0,

            src.width,

            src.height,

        )

        full_label = rasterize_reference(

            geometry=geometry,

            src=src,

            window=full_window,

        )

        mismatch_pixels = 0

        total_pixels = 0

        for row in range(

            0,

            src.height,

            PATCH_STRIDE,

        ):

            for col in range(

                0,

                src.width,

                PATCH_STRIDE,

            ):

                height = min(

                    PATCH_SIZE,

                    src.height - row,

                )

                width = min(

                    PATCH_SIZE,

                    src.width - col,

                )

                window = Window(

                    col,

                    row,

                    width,

                    height,

                )

                window_label = rasterize_reference(

                    geometry=geometry,

                    src=src,

                    window=window,

                )

                expected_label = full_label[

                    row:row + height,

                    col:col + width,

                ]

                mismatch_pixels += int(

                    np.count_nonzero(

                        window_label != expected_label

                    )

                )

                total_pixels += (
                    height * width
                )

        if mismatch_pixels > 0:

            raise RuntimeError(

                f"Window rasterization mismatch: "

                f"{event_id}, "

                f"{mismatch_pixels:,} pixels."

            )

        print(

            f"[OK] {event_id}: "

            f"{total_pixels:,} pixels checked, "

            "zero rasterization mismatches."

        )


# %% 23. Select representative valid event

def select_valid_pair(
    pairs: list[dict],
    reference_store: ReferenceStore,
) -> dict | None:
    """
    Select a valid reference event for spatial diagnostics.
    """

    for pair in pairs:

        with rasterio.open(
            pair["t0_path"]
        ) as src:

            geometry = reference_store.get_geometry(

                pair["event_id"],

                src.crs,

            )

        if geometry is not None:

            return pair

    return None


# %% 24. Main verification workflow

def main() -> None:
    """
    Verify original SHP derived datasets.

    Outputs
    -------
    1. Event matching summary.
    2. Complete patch inventory.
    3. Active patch inventory.
    4. Invalid reference event report.
    5. Tensor verification.
    6. T0 observation consistency verification.
    7. Invalid reference verification.
    8. Window rasterization verification.
    9. Reference alignment diagnostics.

    """

    torch.set_num_threads(4)

    torch.manual_seed(
        RANDOM_SEED
    )

    np.random.seed(
        RANDOM_SEED
    )

    random.seed(
        RANDOM_SEED
    )

    print("=" * 75)

    print(
        "ASPRS 2026 GEOCHALLENGE"
    )

    print(
        "STEP 04: ORIGINAL SHP DATASET"
    )

    print("=" * 75)

    print(
        f"[INFO] Input directory: "
        f"{INPUT_DIR}"
    )

    print(
        f"[INFO] Reference: "
        f"{REFERENCE_SHP_PATH}"
    )

    print(
        f"[INFO] Event ID field: "
        f"{REFERENCE_ID_FIELD}"
    )

    print(
        f"[INFO] Geometry repair: "
        f"{REPAIR_INVALID_GEOMETRIES}"
    )

    print(
        f"[INFO] Invalid geometry as NoData: "
        f"{INVALID_GEOMETRY_AS_NODATA}"
    )

    print(
        f"[INFO] Resolution: "
        f"{SPATIAL_RESOLUTION_M:g} m"
    )

    print(
        f"[INFO] Reflectance scale: "
        f"{REFLECTANCE_SCALE}"
    )

    print(
        "[INFO] Existing Band 12: Ignored"
    )

    print(
        "[INFO] Physical patch extraction: Disabled"
    )
    print(f"[INFO] Splits: {SPLITS}")
    print(f"[INFO] Required stages: {TEMPORAL_STAGES}")
    print("[INFO] Validity: T0 only")

    # %% Prepare complete inventory

    pairs, indices, references = (
        prepare_dataset_indices()
    )

    # %% Verify configured experiments

    for experiment in EXPERIMENTS:

        print(
            "\n" + "=" * 70
        )

        print(
            f"[INFO] Testing experiment: "
            f"{experiment}"
        )

        loaders = create_dataloaders(

            experiment=experiment,

            num_workers=0,

            batch_size=BATCH_SIZE,

            indices=indices,

        )

        for split, loader in loaders.items():

            print(
                f"\n[INFO] Testing {split}"
            )

            loader.dataset.augment = False

            try:

                batch = next(
                    iter(loader)
                )

                inspect_batch(

                    batch,

                    experiment,

                )

            finally:

                loader.dataset.close()

        if experiment == "T0":

            export_patch_index(
                loaders
            )

    # %% Verify T0 observation consistency

    print(
        "\n[T0 OBSERVATION CONSISTENCY]"
    )

    verify_temporal_consistency(
        indices
    )

    # %% Verify NoData treatment

    print(
        "\n[INVALID REFERENCE VERIFICATION]"
    )

    verify_invalid_references(
        indices
    )

    # %% Verify spatial rasterization

    print(
        "\n[WINDOW RASTERIZATION VERIFICATION]"
    )

    for split in SPLITS:

        pair = select_valid_pair(

            pairs[split],

            references,

        )

        if pair is not None:

            verify_window_rasterization(

                pair=pair,

                reference_store=references,

            )

    # %% Export spatial diagnostics

    print(
        "\n[REFERENCE ALIGNMENT DIAGNOSTICS]"
    )

    for split in SPLITS:

        pair = select_valid_pair(

            pairs[split],

            references,

        )

        if pair is not None:

            export_reference_check(

                pair=pair,

                reference_store=references,

            )

    # %% Final summary

    print(
        "\n" + "=" * 75
    )

    print(
        "[OK] Original reference events matched."
    )

    print(
        "[OK] T0 experiment verified."
    )

    print(
        "[OK] Invalid references treated as NoData."
    )

    print(
        "[OK] Invalid reference patches excluded "
        "from active DataLoaders."
    )

    print(
        "[OK] Original shapefile remains unchanged."
    )

    print(
        "[OK] Existing Band 12 labels were not used."
    )

    print(
        "[OK] Reference alignment diagnostics exported."
    )

    print(
        "[OK] Dataset verification completed."
    )

    print("=" * 75)


# %% 25. Main execution

if __name__ == "__main__":

    main()
