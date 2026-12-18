# -*- coding: utf-8 -*-
"""
ASPRS 2026 GeoChallenge - Burnmakers
Module: config.py

Purpose:
    Centralize project paths, original vector references,
    dataset configuration, model parameters, training
    controls, inference and evaluation settings.

Dataset profiles:
    Official (default): 10 m, Containment date (T0, Train, Val and Test.

Models:
    1. BurntNetPilot
    2. U-Net
    3. DeepLabV3+
    4. U-Net++
    5. Prithvi EO 2.0 BurnScars 

Reference:
    Original MTBS fire perimeter shapefile.

NOTE: All project configurations are centralized here.
"""


# %% 01. Import libraries

import os
import math

from pathlib import Path


# %% 02. Project configuration

# Original project directory
# PROJECT_ROOT = Path("/data/ASPRS2026_GeoChallenge")

PROJECT_ROOT = Path(__file__).resolve().parent

RANDOM_SEED = 42


# %% 03. Original vector reference

# Original reference path
# REFERENCE_SHP_PATH = (
#     PROJECT_ROOT
#     / "FireSeg"
#     / "mtbs_perims_start2020_irwinid_matched"
#     / "mtbs_perims_start2020_irwinid_matched.shp"
# )

# Specify the local reference shapefile
REFERENCE_SHP_PATH = PROJECT_ROOT / "data" / "reference" / "mtbs_perimeters.shp"

REFERENCE_URI = (
    f"zip://{REFERENCE_SHP_PATH}"
    if REFERENCE_SHP_PATH.suffix.lower() == ".zip"
    else str(REFERENCE_SHP_PATH)
)

# Attributes in the shapefile

REFERENCE_ID_FIELD = "event_id"

REFERENCE_SOURCE = "original_shp"

REFERENCE_ORIGINAL_CRS = "EPSG:4269"


# %% 03.1 Additional reference attributes

REFERENCE_AREA_FIELD = "burnbndac"

REFERENCE_LANDCOVER_FIELD = "LC_NAME"

REFERENCE_LANDCOVER_PROPORTION_FIELD = "LC_PROP"

REFERENCE_IRWIN_FIELD = "irwinid"


# %% 03.2 Reference rasterization

USE_EXISTING_RASTER_LABEL = False

RASTERIZE_ALL_TOUCHED = False

# NOTE: RASTERIZE_ALL_TOUCHED uses pixel center inclusion.


# %% 03.3 Invalid geometry handling

REPAIR_INVALID_GEOMETRIES = False

INVALID_GEOMETRY_AS_NODATA = True

# NOTE: Invalid events remain in the metadata inventory but are skipped by active DataLoaders.

# %% 04. Input dataset

USE_SIMULATION = False
RUN_NAME = "official"

INPUT_DIR = PROJECT_ROOT / "S2_images"

SPLITS = ("train", "val", "test")

INPUT_SPLIT_NAMES = {
    split: split.capitalize()
    for split in SPLITS
}

INPUT_SPLIT_DIRS = {
    split: INPUT_DIR / INPUT_SPLIT_NAMES[split]
    for split in SPLITS
}

HAS_INDEPENDENT_TEST = True
EVALUATION_SPLIT = "test"

# %% 05. Spatial configuration

SPATIAL_RESOLUTION_M = 10.0

# NOTE: EPSG:5070 is an equal area projection suitable
#       for the contiguous United States.

AREA_CRS = "EPSG:5070"

AREA_UNIT = "acres"

SQUARE_METRES_PER_ACRE = 4046.8564224


# %% 06. Temporal configuration

TEMPORAL_STAGES = ("t0",)

# NOTE: T0 represents the first Sentinel-2 observation
#       following fire containment.

# NOTE: t0 = image after containment 


# %% 07. Spectral configuration

SPECTRAL_BANDS = (
    "B2",
    "B3",
    "B4",
    "B5",
    "B6",
    "B7",
    "B8",
    "B8A",
    "B11",
    "B12",
)

N_BANDS = len(SPECTRAL_BANDS)

# NOTE: Rasterio band indices start from 1.

SPECTRAL_BAND_INDICES = tuple(
    range(1, N_BANDS + 1)
)

SCL_BAND_INDEX = 11

EXPECTED_TOTAL_BANDS = 12

LABEL_BAND_INDEX = 12

# NOTE: Simulation and official GeoTIFF structure:
#
#       Bands 1 to 10: Spectral reflectance
#       Band 11:       Scene Classification Layer
#       Band 12:       Existing raster reference


# %% 08. Output directories

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / RUN_NAME
)

INSPECTION_DIR = OUTPUT_DIR / "inspection"

REFERENCE_CHECK_DIR = (
    INSPECTION_DIR
    / "reference_checks"
)


MODEL_DIR = OUTPUT_DIR / "models"

HISTORY_DIR = OUTPUT_DIR / "history"

METRICS_DIR = OUTPUT_DIR / "metrics"

ONNX_DIR = OUTPUT_DIR / "onnx"

LOG_DIR = OUTPUT_DIR / "logs"


# %% 9. Patch configuration

PATCH_SIZE = 256

PATCH_STRIDE = 256

# NOTE: Edge windows are padded to PATCH_SIZE.


# %% 10.1 Physical preprocessing

PREPROCESS_WORKERS = 16

COMPRESS_PATCHES = False

USE_PRECOMPUTED_PATCHES = False

# NOTE: Read image windows directly from GeoTIFF files.


# %% 10.2 Background patches

KEEP_BACKGROUND_PATCHES = True

# %% 11. Label configuration

UNBURNED_LABEL = 0

BURNED_LABEL = 1

IGNORE_LABEL = 255

NODATA_VALUE = -9999

# NOTE: Output classification encoding:
#
#       0   = Unburned
#       1   = Burned
#       255 = Ignored observation

# NOTE: Probability output NoData value = -9999.

# %% 12. Model configuration

MODEL_NAMES = (
    "burntnet",
    "unet",
    "deeplabv3plus",
    "unetpp",
    "prithvi",
)

NUM_CLASSES = 1

# NOTE: Initial channel width for BurntNetPilot.

BASE_CHANNELS = 16

# NOTE: Use a consistent encoder for the three
#       established segmentation architectures.

ENCODER_NAME = "resnet34"

# NOTE: CNN models train from random initialization.
# Prithvi uses the official pretrained BurnScars checkpoint.

# %% 12.1 Supported experiments

EXPERIMENTS = {
    "T0": {
        "stages": ("t0",),
        "in_channels": N_BANDS,
    },
}

MODEL_EXPERIMENTS = {
    name: ("T0",)
    for name in MODEL_NAMES
}

ENCODER_WEIGHTS = None

# %% 12.2 Prithvi EO 2.0 BurnScars configuration

PRITHVI_PRETRAINED_DIR = PROJECT_ROOT / "pretrained" / "prithvi_burnscars"
PRITHVI_CONFIG_PATH = PRITHVI_PRETRAINED_DIR / "burn_scars_config.yaml"
PRITHVI_CHECKPOINT_PATH = (
    PRITHVI_PRETRAINED_DIR / "Prithvi_EO_V2_300M_BurnScars.pt"
)

# NOTE: Zero-based tensor indices, not Rasterio band numbers.
PRITHVI_BANDS = ("B2", "B3", "B4", "B8A", "B11", "B12")
PRITHVI_BAND_INDICES = tuple(
    SPECTRAL_BANDS.index(band) for band in PRITHVI_BANDS
)
PRITHVI_IN_CHANNELS = len(PRITHVI_BANDS)
PRITHVI_NUM_FRAMES = 1
PRITHVI_NUM_CLASSES = 2
PRITHVI_UNBURNED_CLASS = 0
PRITHVI_BURNED_CLASS = 1
PRITHVI_PATCH_SIZE = PATCH_SIZE

# NOTE: models.py reads normalization from the official YAML.

# NOTE: Freeze encoder and neck; train decoder and head.
PRITHVI_FREEZE_ENCODER = True
PRITHVI_TRAIN_DECODER = True
PRITHVI_TRAIN_HEAD = True
PRITHVI_UNFREEZE_LAST_N_BLOCKS = 0

# NOTE: Batch size 4 requires a full optimizer smoke test.
PRITHVI_BATCH_SIZE = 4
PRITHVI_LEARNING_RATE = 1e-4
PRITHVI_ENCODER_LEARNING_RATE = 1e-5
PRITHVI_WEIGHT_DECAY = 1e-4
PRITHVI_USE_AMP = True

# Encoder-specific LR is reserved for future partial fine-tuning.
MODEL_TRAINING_OVERRIDES = {
    "prithvi": {
        "batch_size": PRITHVI_BATCH_SIZE,
        "learning_rate": PRITHVI_LEARNING_RATE,
        "weight_decay": PRITHVI_WEIGHT_DECAY,
        "use_amp": PRITHVI_USE_AMP,
    },
}


# %% 13. Training parameters

BATCH_SIZE = 4

NUM_EPOCHS = 50

LEARNING_RATE = 1e-4

WEIGHT_DECAY = 1e-4

USE_AMP = True

# NOTE: Optimizer is AdamW, implemented in train.py.

# %% 13.1 Model selection

PRIMARY_METRIC = "iou"

VALIDATION_METRIC = "pixel_iou"

CHECKPOINT_METRIC = "iou"

# NOTE: Select the best checkpoint based on the
#            highest global validation pixel IoU.

# NOTE: Accumulate TP, FP, TN and FN over all
#            valid validation pixels.


# %% 13.2 Loss function configuration

# NOTE: All five official models use an identical BCE + IoU loss.

LOSS_NAME = "bce_iou"

BCE_WEIGHT = 0.5
IOU_WEIGHT = 0.5
DICE_WEIGHT = 0.5  # Retained for compatibility; inactive.

LOSS_EPSILON = 1e-6


# %% 13.3 DataLoader configuration

NUM_WORKERS = 8

PIN_MEMORY = True

PERSISTENT_WORKERS = True

PREFETCH_FACTOR = 2

RASTER_CACHE_SIZE = 4

# NOTE: Each DataLoader worker maintains independent
#       raster handles.

# NOTE: RASTER_CACHE_SIZE limits the number of open
#       raster handles per worker.

# %% 13.4 Observation quality

# NOTE: Sentinel-2 Scene Classification Layer:
#
#       0  = No data
#       1  = Saturated or defective
#       2  = Dark area / topographic shadow
#       3  = Cloud shadows
#       4  = Vegetation
#       5  = Not vegetated
#       6  = Water
#       7  = Unclassified
#       8  = Cloud medium probability
#       9  = Cloud high probability
#       10 = Thin cirrus
#       11 = Snow or ice

VALID_SCL_CLASSES = (2, 4, 5, 6, 7)

INVALID_SCL_CLASSES = (0, 1, 3, 8, 9, 10, 11)

USE_COMMON_VALID_MASK = False


# %% 13.5 Reflectance normalization

REFLECTANCE_SCALE = 10000.0

REFLECTANCE_MIN = 0.0

REFLECTANCE_MAX = 1.0

# NOTE: Initial normalization:
#
#       Reflectance = Raw value / REFLECTANCE_SCALE
#
#       Clip reflectance to [0, 1].

# NOTE: Sampled verification values support the current
#       reflectance scaling configuration.


# %% 13.6 Training augmentation

USE_AUGMENTATION = True

FLIP_PROBABILITY = 0.5

ROTATION_PROBABILITY = 0.5

# NOTE: Spatial augmentation:
#
#       1. Horizontal flip.
#       2. Vertical flip.
#       3. Rotation by 90, 180 or 270 degrees.


# %% 13.7 Learning rate scheduler

USE_LR_SCHEDULER = True

SCHEDULER_PATIENCE = 5

SCHEDULER_FACTOR = 0.5

MIN_LEARNING_RATE = 1e-6

# NOTE: Scheduler is ReduceLROnPlateau.

# NOTE: Scheduler monitors global validation IoU.

# NOTE: Scheduler mode is "max".


# %% 13.8 Early stopping

USE_EARLY_STOPPING = True

EARLY_STOPPING_PATIENCE = 15

EARLY_STOPPING_MIN_DELTA = 0.0

# NOTE: Stop training after 15 consecutive epochs
#       without improvement in validation IoU.

# NOTE: Maximum training duration remains 50 epochs.

# %% 13.9 Gradient clipping

USE_GRADIENT_CLIPPING = True

MAX_GRAD_NORM = 1.0

# NOTE: Gradient clipping controls extreme gradient
#       magnitudes during optimization.


# %% 13.10 Checkpoint management

SAVE_LAST_CHECKPOINT = True

# NOTE: best_model.pth stores the checkpoint with
#       the highest validation IoU.


# %% 14. Inference configuration

INFERENCE_PATCH_SIZE = 256

INFERENCE_STRIDE = 128

PREDICTION_THRESHOLD = 0.5

# NOTE: Inference uses 50% overlap between patches.

# %% 15. Final evaluation configuration

EVALUATION_METRICS = (
    "iou",
    "f1",
    "precision",
    "recall",
    "accuracy",
    "specificity",
)

ENABLE_VECTOR_IOU = True

# NOTE: Pixel IoU is the primary evaluation metric.

# NOTE: Pixel IoU reference:
#       Original SHP rasterized onto the exact
#       Sentinel-2 image grid.

# NOTE: Vector IoU reference:
#       Original vector fire perimeter geometry.

# NOTE: Vector IoU calculation:
#
#       Intersection area / Union area

# NOTE: metrics.py passed all CPU verification tests.


# %% 15.1 NWCG fire size classes

# NOTE: United States National Wildfire Coordinating Group (NWCG).
#       Glossary of Wildland Fire, PMS 205: size class of fire.
# Source:
# https://www.nwcg.gov/publications/pms205/nwcg-glossary-of-wildland-fire-pms-205/size-class-of-fire

FIRE_SIZE_STANDARD = "NWCG PMS 205"
FIRE_SIZE_CATEGORIES = tuple("ABCDEFG")
FIRE_SIZE_THRESHOLDS_ACRES = (0.25, 10.0, 100.0, 300.0, 1000.0, 5000.0)

FIRE_SIZE_CLASS_DESCRIPTIONS = {
    "A": "0 to 0.25 ac (inclusive)",
    "B": "> 0.25 to < 10 ac",
    "C": "10 to < 100 ac",
    "D": "100 to < 300 ac",
    "E": "300 to < 1000 ac",
    "F": "1000 to < 5000 ac",
    "G": ">= 5000 ac",
}


def classify_fire_size(area_acres: float | None) -> str:
    """Return NWCG class A-G for a finite, nonnegative area in acres."""

    if area_acres is None:
        return "Unknown"

    try:
        area = float(area_acres)
    except (TypeError, ValueError):
        return "Unknown"

    if not math.isfinite(area) or area < 0:
        return "Unknown"

    if area <= FIRE_SIZE_THRESHOLDS_ACRES[0]:
        return "A"

    for label, upper in zip(
        FIRE_SIZE_CATEGORIES[1:-1], FIRE_SIZE_THRESHOLDS_ACRES[1:]
    ):
        if area < upper:
            return label

    return "G"


# %% 16. Output directory initialization

def create_directories() -> None:
    """Initialize project output directories."""

    directories = (
        INSPECTION_DIR,
        REFERENCE_CHECK_DIR,
        MODEL_DIR,
        HISTORY_DIR,
        METRICS_DIR,
        ONNX_DIR,
        LOG_DIR,
    )

    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)

    print("[OK] Output directories initialized.")

# %% 17. Input validation

def validate_input(
    input_dir: Path,
) -> None:
    """
    Validate imagery directories and existing splits.

    Parameters
    ----------
    input_dir : Path
        Directory containing Sentinel-2 imagery.

    Raises
    ------
    FileNotFoundError
        If the input directory or a required split
        does not exist.
    """

    if not input_dir.is_dir():

        raise FileNotFoundError(
            f"Input directory not found: {input_dir}"
        )

    print(
        f"[OK] Input directory: {input_dir}"
    )

    for split in SPLITS:

        split_dir = input_dir / INPUT_SPLIT_NAMES[split]

        if not split_dir.is_dir():

            raise FileNotFoundError(
                f"Missing dataset split: {split_dir}"
            )

        print(
            f"[OK] {split}: {split_dir}"
        )


# %% 18. Original reference validation

def validate_reference() -> None:
    """
    Validate the original fire perimeter reference.

    NOTE: Supports ZIP archives and extracted shapefiles.
    """

    if not REFERENCE_SHP_PATH.is_file():

        raise FileNotFoundError(
            f"Original reference not found: "
            f"{REFERENCE_SHP_PATH}"
        )

    suffix = REFERENCE_SHP_PATH.suffix.lower()

    if suffix not in (".zip", ".shp"):

        raise ValueError(
            f"Unsupported reference format: {suffix}"
        )

    # NOTE: Confirm essential shapefile components.

    if suffix == ".shp":

        for extension in (
            ".shx",
            ".dbf",
            ".prj",
        ):

            component = REFERENCE_SHP_PATH.with_suffix(
                extension
            )

            if not component.is_file():

                raise FileNotFoundError(
                    f"Missing shapefile component: "
                    f"{component}"
                )

    if not REFERENCE_ID_FIELD.strip():

        raise ValueError(
            "REFERENCE_ID_FIELD must be configured."
        )

    print(
        f"[OK] Original reference: "
        f"{REFERENCE_SHP_PATH}"
    )

    print(
        f"[OK] Reference URI: {REFERENCE_URI}"
    )

    print(
        f"[INFO] Reference ID field: "
        f"{REFERENCE_ID_FIELD}"
    )

    print(
        "[NOTE] Reference field matching will be "
        "verified in dataset.py."
    )


# %% 19. Experimental setting validation

def validate_prithvi_settings(check_files: bool = False) -> None:
    """Validate Prithvi settings without loading model dependencies.

    NOTE: File checks are optional so CNN workflows can run independently.
    """
    if "prithvi" not in MODEL_NAMES:
        return

    if check_files:
        for path in (PRITHVI_CONFIG_PATH, PRITHVI_CHECKPOINT_PATH):
            if not path.is_file():
                raise FileNotFoundError(f"Missing Prithvi file: {path}")

    if PRITHVI_IN_CHANNELS != 6 or PRITHVI_BAND_INDICES != (0, 1, 2, 7, 8, 9):
        raise ValueError("Unexpected Prithvi spectral band configuration.")
    if PRITHVI_NUM_FRAMES != 1 or PRITHVI_NUM_CLASSES != 2:
        raise ValueError("BurnScars requires one frame and two original classes.")
    if (PRITHVI_UNBURNED_CLASS, PRITHVI_BURNED_CLASS) != (0, 1):
        raise ValueError("Unexpected BurnScars class order.")
    if PRITHVI_PATCH_SIZE != PATCH_SIZE or PATCH_SIZE != 256:
        raise ValueError("Current verified Prithvi patch size is 256.")
    if MODEL_EXPERIMENTS["prithvi"] != ("T0",):
        raise ValueError("Prithvi supports T0 only.")
    if not 0 <= PRITHVI_UNFREEZE_LAST_N_BLOCKS <= 24:
        raise ValueError("Invalid number of encoder blocks.")
    if not PRITHVI_FREEZE_ENCODER and PRITHVI_UNFREEZE_LAST_N_BLOCKS:
        raise ValueError("Choose full or partial encoder fine-tuning, not both.")
    if not (
        PRITHVI_TRAIN_DECODER or PRITHVI_TRAIN_HEAD
        or not PRITHVI_FREEZE_ENCODER or PRITHVI_UNFREEZE_LAST_N_BLOCKS > 0
    ):
        raise ValueError("Prithvi requires trainable parameters.")
    if PRITHVI_BATCH_SIZE < 1 or PRITHVI_WEIGHT_DECAY < 0:
        raise ValueError("Invalid Prithvi batch size or weight decay.")
    if min(PRITHVI_LEARNING_RATE, PRITHVI_ENCODER_LEARNING_RATE) <= 0:
        raise ValueError("Prithvi learning rates must be positive.")

    print("[OK] Prithvi settings validated.")


def validate_settings() -> None:
    """
    Validate consistency of project configuration.

    Raises
    ------
    ValueError
        If one or more settings are inconsistent.
    """

    # %% 19.1 Reference configuration

    if REFERENCE_SOURCE != "original_shp":

        raise ValueError(
            "Original SHP must be the reference source."
        )

    if USE_EXISTING_RASTER_LABEL:

        raise ValueError(
            "Existing shifted raster labels "
            "must not be used."
        )

    if REPAIR_INVALID_GEOMETRIES:

        raise ValueError(
            "Geometry repair must remain disabled "
            "for the current experiment."
        )

    if not INVALID_GEOMETRY_AS_NODATA:

        raise ValueError(
            "Invalid reference geometries must be "
            "treated as NoData."
        )

    # %% 19.2 Spatial configuration

    if SPATIAL_RESOLUTION_M <= 0:

        raise ValueError(
            "Spatial resolution must be positive."
        )

    if SQUARE_METRES_PER_ACRE <= 0:

        raise ValueError(
            "Invalid area conversion factor."
        )

    # %% 19.3 Spectral configuration

    if N_BANDS != 10:

        raise ValueError(
            "The current model configuration "
            "requires 10 spectral bands."
        )

    if len(SPECTRAL_BAND_INDICES) != N_BANDS:

        raise ValueError(
            "Spectral band index mismatch."
        )

    if SCL_BAND_INDEX in SPECTRAL_BAND_INDICES:

        raise ValueError(
            "SCL cannot be used as a spectral input."
        )

    if LABEL_BAND_INDEX in SPECTRAL_BAND_INDICES:

        raise ValueError(
            "Reference label cannot be a model input."
        )

    # %% 19.4 Patch dimensions

    if PATCH_SIZE <= 0:

        raise ValueError(
            "PATCH_SIZE must be positive."
        )

    if PATCH_STRIDE != PATCH_SIZE:

        raise ValueError(
            "Nonoverlapping validation patches "
            "are required."
        )

    if PATCH_SIZE % 32 != 0:

        raise ValueError(
            "PATCH_SIZE must be divisible by 32 "
            "for the configured model encoders."
        )

    if USE_PRECOMPUTED_PATCHES:

        raise ValueError(
            "Current dataset implementation requires "
            "direct GeoTIFF window reading."
        )

    if not KEEP_BACKGROUND_PATCHES:

        raise ValueError(
            "Valid background patches must be retained."
        )

    # %% 19.5 Label configuration

    if UNBURNED_LABEL != 0:

        raise ValueError(
            "Unburned label must equal zero."
        )

    if BURNED_LABEL != 1:

        raise ValueError(
            "Burned label must equal one."
        )

    if IGNORE_LABEL in (
        UNBURNED_LABEL,
        BURNED_LABEL,
    ):

        raise ValueError(
            "Ignore label must differ from valid labels."
        )

    # %% 19.6 Loss configuration

    if LOSS_NAME not in ("bce_dice", "bce_iou", "iou"):
        raise ValueError(f"Unsupported training loss: {LOSS_NAME}")

    if min(BCE_WEIGHT, DICE_WEIGHT, IOU_WEIGHT) < 0:
        raise ValueError("Loss weights must be nonnegative.")

    if LOSS_NAME in ("bce_dice", "bce_iou"):
        overlap_weight = DICE_WEIGHT if LOSS_NAME == "bce_dice" else IOU_WEIGHT
        if abs(BCE_WEIGHT + overlap_weight - 1.0) > 1e-6:
            raise ValueError("Active loss weights must sum to one.")

    if LOSS_EPSILON <= 0:

        raise ValueError(
            "LOSS_EPSILON must be positive."
        )

    # %% 19.7 Observation validity
    
    if USE_COMMON_VALID_MASK:
        raise ValueError(
            "T0 experiments require single observation validity."
        )
    
    if TEMPORAL_STAGES != ("t0",):
        raise ValueError(
            "Official imagery requires T0 only."
        )

    # %% 19.8 Reflectance normalization

    if REFLECTANCE_SCALE <= 0:

        raise ValueError(
            "Reflectance scale must be positive."
        )

    if REFLECTANCE_MIN >= REFLECTANCE_MAX:

        raise ValueError(
            "Invalid reflectance clipping range."
        )

    # %% 19.9 Model configuration

    if NUM_CLASSES != 1:

        raise ValueError(
            "Binary segmentation requires "
            "one output channel."
        )

    if BASE_CHANNELS <= 0:

        raise ValueError(
            "BASE_CHANNELS must be positive."
        )

    for name, settings in EXPERIMENTS.items():

        expected_channels = (
            len(settings["stages"])
            * N_BANDS
        )

        if settings["in_channels"] != expected_channels:

            raise ValueError(
                f"Incorrect input channels: {name}"
            )

        if not set(settings["stages"]).issubset(
            TEMPORAL_STAGES
        ):

            raise ValueError(
                f"Unsupported temporal stage: {name}"
            )

    if set(MODEL_EXPERIMENTS) != set(MODEL_NAMES):
        raise ValueError("Model experiment registration mismatch.")

    for name, supported in MODEL_EXPERIMENTS.items():
        if not supported or not set(supported).issubset(EXPERIMENTS):
            raise ValueError(f"Invalid supported experiments: {name}")

    validate_prithvi_settings()

    # %% 19.10 Training parameters

    if BATCH_SIZE <= 0:

        raise ValueError(
            "BATCH_SIZE must be positive."
        )

    if NUM_EPOCHS <= 0:

        raise ValueError(
            "NUM_EPOCHS must be positive."
        )

    if LEARNING_RATE <= 0:

        raise ValueError(
            "LEARNING_RATE must be positive."
        )

    if WEIGHT_DECAY < 0:

        raise ValueError(
            "WEIGHT_DECAY must be nonnegative."
        )

    # %% 19.11 DataLoader configuration

    if NUM_WORKERS < 0:

        raise ValueError(
            "NUM_WORKERS must be nonnegative."
        )

    if PREFETCH_FACTOR < 1:

        raise ValueError(
            "PREFETCH_FACTOR must be at least one."
        )

    if RASTER_CACHE_SIZE < 2:

        raise ValueError(
            "RASTER_CACHE_SIZE must be at least two."
        )

    # %% 19.12 Augmentation

    if not 0 <= FLIP_PROBABILITY <= 1:

        raise ValueError(
            "Invalid flip probability."
        )

    if not 0 <= ROTATION_PROBABILITY <= 1:

        raise ValueError(
            "Invalid rotation probability."
        )

    # %% 19.13 Learning rate scheduler

    if USE_LR_SCHEDULER:

        if SCHEDULER_PATIENCE < 0:

            raise ValueError(
                "Scheduler patience must be nonnegative."
            )

        if not 0 < SCHEDULER_FACTOR < 1:

            raise ValueError(
                "Scheduler factor must be between zero "
                "and one."
            )

        if not 0 < MIN_LEARNING_RATE <= LEARNING_RATE:

            raise ValueError(
                "Invalid minimum learning rate."
            )

    # %% 19.14 Early stopping

    if USE_EARLY_STOPPING:

        if EARLY_STOPPING_PATIENCE < 1:

            raise ValueError(
                "Early stopping patience must be positive."
            )

        if EARLY_STOPPING_MIN_DELTA < 0:

            raise ValueError(
                "Early stopping minimum delta "
                "must be nonnegative."
            )

    # %% 19.15 Gradient clipping

    if USE_GRADIENT_CLIPPING:

        if MAX_GRAD_NORM <= 0:

            raise ValueError(
                "MAX_GRAD_NORM must be positive."
            )

    # %% 19.16 Inference parameters

    if INFERENCE_PATCH_SIZE <= 0:

        raise ValueError(
            "Inference patch size must be positive."
        )

    if INFERENCE_PATCH_SIZE % 32 != 0:

        raise ValueError(
            "Inference patch size must be divisible by 32."
        )

    if not (
        0 < INFERENCE_STRIDE <= INFERENCE_PATCH_SIZE
    ):

        raise ValueError(
            "Invalid inference stride."
        )

    if not (
        0 < PREDICTION_THRESHOLD < 1
    ):

        raise ValueError(
            "Prediction threshold must be between "
            "zero and one."
        )

    # %% 19.17 Evaluation configuration

    if PRIMARY_METRIC != "iou":

        raise ValueError(
            "IoU must remain the primary metric."
        )

    if VALIDATION_METRIC != "pixel_iou":

        raise ValueError(
            "Validation must use pixel IoU."
        )

    if CHECKPOINT_METRIC != PRIMARY_METRIC:

        raise ValueError(
            "Checkpoint and primary metrics must agree."
        )

    if PRIMARY_METRIC not in EVALUATION_METRICS:

        raise ValueError(
            "Primary metric missing from evaluation metrics."
        )

    # %% 19.18 NWCG fire size classes

    if (
        FIRE_SIZE_CATEGORIES != tuple("ABCDEFG")
        or FIRE_SIZE_THRESHOLDS_ACRES
        != (0.25, 10.0, 100.0, 300.0, 1000.0, 5000.0)
    ):
        raise ValueError("NWCG fire size thresholds must remain unchanged.")

    print(
        "[OK] Experimental settings validated."
    )


# %% 20. Configuration summary

def print_configuration() -> None:
    """Display the active project configuration."""

    patch_width_km = (
        PATCH_SIZE
        * SPATIAL_RESOLUTION_M
        / 1000
    )

    inference_overlap = (
        1.0
        - INFERENCE_STRIDE / INFERENCE_PATCH_SIZE
    )

    print("=" * 75)

    print("ASPRS 2026 GEOCHALLENGE")

    print("PROJECT CONFIGURATION")

    print("=" * 75)

    # %% Project

    print("\n[PROJECT]")

    print(f"Project root:       {PROJECT_ROOT}")

    print(f"Dataset:            {RUN_NAME}")

    print(f"Input directory:    {INPUT_DIR}")

    print(f"Output directory:   {OUTPUT_DIR}")

    print(f"Random seed:        {RANDOM_SEED}")

    # %% Original reference

    print("\n[ORIGINAL REFERENCE]")

    print(f"Reference source:   {REFERENCE_SOURCE}")

    print(f"Reference path:     {REFERENCE_SHP_PATH}")

    print(f"Reference ID:       {REFERENCE_ID_FIELD}")

    print(f"Reference CRS:      {REFERENCE_ORIGINAL_CRS}")

    print(f"Existing labels:    {USE_EXISTING_RASTER_LABEL}")

    print(f"All touched:        {RASTERIZE_ALL_TOUCHED}")

    print(f"Geometry repair:    {REPAIR_INVALID_GEOMETRIES}")

    print(f"Invalid as NoData:  {INVALID_GEOMETRY_AS_NODATA}")

    print(f"Area CRS:           {AREA_CRS}")

    print(f"Area unit:          {AREA_UNIT}")

    # %% Dataset

    print("\n[DATASET]")

    print(f"Existing splits:    {SPLITS}")
    for split, directory in INPUT_SPLIT_DIRS.items():
        print(f"  {split}: {directory}")

    print(f"Temporal stages:    {TEMPORAL_STAGES}")

    print(f"Resolution:         {SPATIAL_RESOLUTION_M:g} m")

    print(f"Spectral bands:     {N_BANDS}")

    print(f"Total bands:        {EXPECTED_TOTAL_BANDS}")

    print(f"Valid SCL classes:  {VALID_SCL_CLASSES}")

    print(f"Common validity:    {USE_COMMON_VALID_MASK}")
    
    print("Observation mask:   T0 only")

    print(f"Reflectance scale:  {REFLECTANCE_SCALE}")

    print(
        f"Reflectance range:  "
        f"[{REFLECTANCE_MIN}, {REFLECTANCE_MAX}]"
    )

    # %% Patches

    print("\n[PATCH CONFIGURATION]")

    print(f"Patch size:         {PATCH_SIZE}")

    print(f"Patch stride:       {PATCH_STRIDE}")

    print(f"Patch width:        {patch_width_km:.2f} km")

    print(f"Precomputed:        {USE_PRECOMPUTED_PATCHES}")

    print(f"Keep background:    {KEEP_BACKGROUND_PATCHES}")

    # %% Models

    print("\n[MODELS]")

    print(f"Models:             {MODEL_NAMES}")

    print(f"Encoder:            {ENCODER_NAME}")

    print(f"Encoder weights:    {ENCODER_WEIGHTS}")

    print(f"Output channels:    {NUM_CLASSES}")

    print(
        f"Total experiments:  "
        f"{sum(len(MODEL_EXPERIMENTS[name]) for name in MODEL_NAMES)}"
    )

    print("\n[PRITHVI BURNSCARS]")
    print(f"Checkpoint:         {PRITHVI_CHECKPOINT_PATH}")
    print(f"Configuration:      {PRITHVI_CONFIG_PATH}")
    print(f"Bands:              {PRITHVI_BANDS}")
    print(f"Band indices:       {PRITHVI_BAND_INDICES}")
    print(f"Encoder frozen:     {PRITHVI_FREEZE_ENCODER}")
    print(f"Train decoder:      {PRITHVI_TRAIN_DECODER}")
    print(f"Train head:         {PRITHVI_TRAIN_HEAD}")
    print(f"Batch size:         {PRITHVI_BATCH_SIZE}")
    print(f"Learning rate:      {PRITHVI_LEARNING_RATE}")

    # %% Training

    print("\n[TRAINING]")

    print("Optimizer:          AdamW")

    print(f"Batch size:         {BATCH_SIZE}")

    print(f"Maximum epochs:     {NUM_EPOCHS}")

    print(f"Learning rate:      {LEARNING_RATE}")

    print(f"Weight decay:       {WEIGHT_DECAY}")

    print(f"Mixed precision:    {USE_AMP}")

    print(f"Augmentation:       {USE_AUGMENTATION}")

    # %% DataLoader

    print("\n[DATALOADER]")

    print(f"Workers:            {NUM_WORKERS}")

    print(f"Pin memory:         {PIN_MEMORY}")

    print(f"Persistent workers: {PERSISTENT_WORKERS}")

    print(f"Prefetch factor:    {PREFETCH_FACTOR}")

    print(f"Raster cache size:  {RASTER_CACHE_SIZE}")

    # %% Loss function

    print("\n[LOSS FUNCTION]")

    print(f"Loss:               {LOSS_NAME}")

    print(f"BCE weight:         {0.0 if LOSS_NAME == 'iou' else BCE_WEIGHT}")
    if LOSS_NAME == "bce_dice":
        print(f"Dice weight:        {DICE_WEIGHT}")
    else:
        print(f"IoU weight:         {1.0 if LOSS_NAME == 'iou' else IOU_WEIGHT}")

    print(f"Epsilon:            {LOSS_EPSILON}")

    # %% Learning rate scheduler

    print("\n[LEARNING RATE SCHEDULER]")

    print(f"Enabled:            {USE_LR_SCHEDULER}")

    print("Scheduler:          ReduceLROnPlateau")

    print(f"Monitoring metric:  {CHECKPOINT_METRIC}")

    print(f"Patience:           {SCHEDULER_PATIENCE}")

    print(f"Reduction factor:   {SCHEDULER_FACTOR}")

    print(f"Minimum LR:         {MIN_LEARNING_RATE}")

    # %% Early stopping

    print("\n[EARLY STOPPING]")

    print(f"Enabled:            {USE_EARLY_STOPPING}")

    print(f"Patience:           {EARLY_STOPPING_PATIENCE}")

    print(f"Minimum delta:      {EARLY_STOPPING_MIN_DELTA}")

    # %% Gradient clipping

    print("\n[GRADIENT CLIPPING]")

    print(f"Enabled:            {USE_GRADIENT_CLIPPING}")

    print(f"Maximum norm:       {MAX_GRAD_NORM}")

    # %% Checkpoints

    print("\n[CHECKPOINTS]")

    print(f"Save last:          {SAVE_LAST_CHECKPOINT}")

    print(f"Model directory:    {MODEL_DIR}")

    print(f"History directory:  {HISTORY_DIR}")

    print(f"Log directory:      {LOG_DIR}")

    # %% Inference

    print("\n[INFERENCE]")

    print(f"Patch size:         {INFERENCE_PATCH_SIZE}")

    print(f"Stride:             {INFERENCE_STRIDE}")

    print(f"Patch overlap:      {inference_overlap:.0%}")

    print(f"Threshold:          {PREDICTION_THRESHOLD}")

    # %% Evaluation

    print("\n[EVALUATION]")

    print(f"Primary metric:     {PRIMARY_METRIC}")

    print(f"Validation metric:  {VALIDATION_METRIC}")

    print(f"Checkpoint metric:  {CHECKPOINT_METRIC}")

    print(f"Final vector IoU:   {ENABLE_VECTOR_IOU}")
    print(f"Evaluation split:   {EVALUATION_SPLIT}")
    print(f"Independent test:   {HAS_INDEPENDENT_TEST}")
    print("[NOTE] Val is used for checkpoint selection; Test for final evaluation.")

    print(f"Metrics:            {EVALUATION_METRICS}")

    # %% Fire size

    print("\n[FIRE SIZE CLASSES]")
    print(f"Standard:           {FIRE_SIZE_STANDARD}")

    for label, description in FIRE_SIZE_CLASS_DESCRIPTIONS.items():
        print(f"Class {label}:            {description}")

    # %% Experiments

    print("\n[EXPERIMENTS]")

    for name, settings in EXPERIMENTS.items():

        print(
            f"  {name}: "
            f"{settings['in_channels']} input channels"
        )

    print("=" * 75)


# %% 21. Main execution

if __name__ == "__main__":

    validate_settings()
    validate_prithvi_settings(check_files=True)

    validate_input(
        INPUT_DIR
    )

    validate_reference()

    create_directories()

    print_configuration()

    print(
        "\n[OK] Configuration successful."
    )