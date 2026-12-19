# 🔥 BurnMaker

**From satellite imagery to wildfire perimeters.**

**ASPRS 2026 GeoChallenge | Team BurnMakers | Purdue University**

BurnMaker is a multispectral deep learning framework for automated wildfire perimeter mapping. It converts a single suitable post-containment Sentinel-2 observation into a burned area probability map, a binary classification and a GIS-ready wildfire perimeter. Five segmentation architectures provide complementary options for spatial accuracy, computational efficiency and transfer learning.

The repository connects the complete model development workflow in Python with deployment in ENVI through pretrained ONNX models. Users can perform inference without recreating the original training environment.

**[⬇️ Model downloads](https://github.com/wendycks/BurnMaker/releases)** · **[🚀 ENVI quick start](#envi-deployment)** · **[🧠 Models](#model-architectures)** · **[🛠️ Reproduce training](#reproduce-the-training-workflow)**

## 📂 What's in this repository?

| Component | Description |
| :--- | :--- |
| [sentinel2_acquisition.js](sentinel2_acquisition.js) | Google Earth Engine script for wildfire image acquisition, cloud screening, observation selection and 10 m multispectral GeoTIFF export |
| [config.py](config.py) | Dataset paths, spectral bands, model configurations, training hyperparameters and output settings |
| [dataset.py](dataset.py) | Event matching, MTBS geometry validation, rasterization, SCL masking, patch extraction and DataLoaders |
| [models.py](models.py) | Five segmentation architectures with a common binary output interface |
| [train.py](train.py) | Masked BCE + IoU optimization, augmentation, learning rate scheduling and checkpoint selection |
| [metrics.py](metrics.py) | Global confusion matrix and masked segmentation metrics |
| [evaluate.py](evaluate.py) | Independent test evaluation and event-level performance summaries |
| [export_onnx.py](export_onnx.py) | Checkpoint restoration, ONNX conversion and numerical parity verification |
| [requirements.txt](requirements.txt) | Recorded Python package versions |
| [envi/](envi/) | Shared input and output adapters for ENVI deployment |
| [assets/](assets/) | Workflow diagrams, spectral illustrations, model comparisons and case study figures |
| [GitHub Releases](https://github.com/wendycks/BurnMaker/releases/tag/v1.0.0) | Five trained ONNX models and the downloadable example dataset |
| [BurnMaker_examples.zip](https://github.com/wendycks/BurnMaker/releases/download/v1.0.0/BurnMaker_examples.zip) | Five Sentinel-2 sample scenes, predictions from all five models for four independent test fires, MTBS reference perimeters and First Point imagery for the ENVI tutorial |

<details>
<summary>📂 View repository and release organization</summary>

```text
BurnMaker/
├── README.md
├── .gitignore
├── LICENSE
├── requirements.txt
├── sentinel2_acquisition.js
├── config.py
├── dataset.py
├── models.py
├── train.py
├── metrics.py
├── evaluate.py
├── export_onnx.py
├── envi/
│   ├── preprocessor.py
│   └── postprocessor.py
└── assets/

GitHub Releases (v1.0.0)/
├── burntnet_T0.onnx
├── unet_T0.onnx
├── deeplabv3plus_T0.onnx
├── unetpp_T0.onnx
├── prithvi_T0.onnx
└── BurnMaker_examples.zip
    └── examples/
        ├── imagery/
        └── predictions/
            ├── false_color/
            ├── probability/
            ├── binary_mask/
            └── perimeter/
```

Training imagery, full reference datasets, PyTorch checkpoints and generated training outputs are maintained outside the source repository. ONNX models are distributed separately as release assets.

</details>

## Why BurnMaker?

Wildfires alter vegetation cover, ecosystem structure, soils and hydrological processes. Mapping wildfire extent supports damage assessment, post-fire management, ecological monitoring and recovery planning. GIS connects these mapped boundaries to affected infrastructure, communities and land cover, while remote sensing provides consistent observations over large and inaccessible areas.

BurnMaker estimates fire extent by learning the spatial and multispectral characteristics of burned landscapes. Its single observation design reduces the image acquisition and preprocessing burden for operational mapping.
![Wildfire Mapping Abstract](<assets/Wildfire Mapping Abstract.png>)

## 🔄 Project Workflow
The BurnMaker framework consists of three main stages:

![BurnMaker wildfire mapping workflow](assets/project_workflow.png)

The workflow separates computational model development from operational deployment, allowing users to generate wildfire perimeters in ENVI without retraining the models.

## Data and preprocessing

### Satellite imagery and reference data

The dataset uses ESA Sentinel-2 Level-2A surface reflectance from the Google Earth Engine collection [COPERNICUS/S2_SR_HARMONIZED](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED). Harmonization accounts for the radiometric offset introduced by Sentinel-2 Processing Baseline 04.00 in January 2022, allowing observations before and after that change to share a consistent reflectance scale.

The repository includes a [Google Earth Engine acquisition script](sentinel2_acquisition.js) that automates satellite image retrieval, temporal selection, cloud screening, spatial coverage assessment, same-day mosaicking and multispectral image export.

Wildfire perimeters from [Monitoring Trends in Burn Severity (MTBS)](https://www.mtbs.gov/) between 2020 and 2026 were matched with National Interagency Fire Center (NIFC) incident records. The acquisition region was defined using the bounding box of each fire perimeter buffered by 5 km.

### Image acquisition criteria

| Parameter | Selection rule |
| --- | --- |
| Image collection | COPERNICUS/S2_SR_HARMONIZED |
| Fire end date | First available record from FireOutDat, ControlDat or Containmen |
| Pre-fire observation | Suitable observation within 60 days before ignition |
| T0 observation | Closest qualifying acquisition to the reported fire end date |
| T0 search window | 7 days before to 14 days after the fire end date |
| Initial scene screening | Tile-level cloud coverage below 80% |
| Minimum local data coverage | 95% |
| Minimum local clear-pixel fraction | 80%, assessed using SCL |
| Spatial extent | 5 km buffered fire bounding box |
| Output resolution | 10 m |
| Output coordinate system | Local UTM zone |
| Output format | GeoTIFF |

Although pre-fire and post-fire image pairs were collected to characterize fire events, only the T0 observation is supplied to the five trained models. Pre-fire imagery and temporal differencing are not required for deployment.

<details>
<summary>🌍 Reproduce satellite imagery acquisition in Google Earth Engine</summary>

1. Open the [Google Earth Engine Code Editor](https://code.earthengine.google.com/).
2. Copy the contents of `sentinel2_acquisition.js` into the editor.
3. Configure your Earth Engine project and wildfire perimeter asset.
4. Set `STAGE = 1` to select suitable acquisition dates and export the associated quality statistics.
5. Set `STAGE = 2` to export the selected Sentinel-2 imagery to Google Drive.
6. Download the exported GeoTIFFs for subsequent dataset preparation or ENVI deployment.

The acquisition script exports 12-band GeoTIFFs containing:

- Ten Sentinel-2 spectral bands
- Scene Classification Layer (SCL)
- Binary reference label

</details>

### Dataset partitioning

Of 1,558 candidate fires, 1,238 had paired suitable observations, representing 2,476 images across 35 states. Events were stratified by state and assigned to training, validation and independent testing set before patch extraction.

| Partition | Fire events | Target proportion |
| :--- | ---: | ---: |
| Training | 743 | 60% |
| Validation | 248 | 20% |
| Testing | 247 | 20% |
| **Total** | **1,238** | **100%** |

These counts describe the reported paired-image cohort. Dataset verification separately checks matched reference IDs, invalid geometries and usable image patches. Invalid reference geometries are excluded from training and scored evaluation rather than relabeled as unburned land. All patches from a given fire remain within its assigned partition. 

### Spectral inputs

| Model band order | Band | Spectral region | Native resolution |
| ---: | :--- | :--- | ---: |
| 1 | B2 | Blue | 10 m |
| 2 | B3 | Green | 10 m |
| 3 | B4 | Red | 10 m |
| 4 | B5 | Red edge 1 | 20 m |
| 5 | B6 | Red edge 2 | 20 m |
| 6 | B7 | Red edge 3 | 20 m |
| 7 | B8 | Near infrared (NIR) | 10 m |
| 8 | B8A | Narrow near infrared | 20 m |
| 9 | B11 | Shortwave infrared 1 (SWIR) | 20 m |
| 10 | B12 | Shortwave infrared 2 (SWIR) | 20 m |

All bands were placed on a common 10 m image grid. Healthy vegetation typically has strong NIR reflectance, whereas fire-related vegetation loss, char and exposed soil alter NIR and SWIR responses. The red edge and visible bands provide additional information on vegetation condition and surface characteristics. 

<details>
<summary>🛰️ Input preparation and validity masking</summary>

The training rasters contain ten spectral bands, an SCL band (11) and an existing label band (12). The embedded label is not used: reference labels are rasterized directly from the original MTBS polygon onto the corresponding Sentinel-2 image grid.

Reflectance digital numbers are clipped to the range [0, 1]. The SCL is used for validity masking rather than as a model feature.

| SCL classes | Treatment |
| :--- | :--- |
| 2, 4, 5, 6, 7 | Retained observations |
| 0, 1, 3, 8, 9, 10, 11 | Excluded: NoData, defective pixels, cloud shadows, clouds, cirrus and snow/ice |

Raster windows are read on demand. Training and patch evaluation use 256 × 256 pixel patches with a stride of 256 pixels (2.56 km per patch at 10 m). Edge patches are padded when necessary, with padded pixels excluded from loss and metric calculations. Background patches are retained to represent nonburned landscapes.

</details>

## Model architectures

Five models are evaluated under the same metrics. All take 10 input channels at the public interface; Prithvi, which was pretrained on six bands, selects those six internally.

| Architecture | Backbone | Total parameters | Trainable parameters | Spectral bands used |
| :--- | :--- | ---: | ---: | ---: |
| Burnt-Net (adapted) | Lightweight CNN | 489,009 | 489,009 | 10 |
| U-Net | ResNet-34 | 24,458,321 | 24,458,321 | 10 |
| DeepLabV3+ | ResNet-34 | 22,459,409 | 22,459,409 | 10 |
| U-Net++ | ResNet-34 | 26,100,561 | 26,100,561 | 10 |
| Prithvi-EO-2.0-300M-BurnScars | Prithvi ViT | 324,204,674 | 15,597,442 | 6 |

The reported methodology specifies ImageNet initialization for the three ResNet-34 encoder models. The initialization setting is configurable through `ENCODER_WEIGHTS` in `config.py`; use the setting recorded for the actual training run when reproducing experiments.

<details>
<summary>🧩 Burnt-Net — lightweight spatial segmentation</summary>

Inspired by Seydi et al. (2022), our adapted Burnt-Net retains the U-shaped encoder and decoder but replaces the original morphological MRM and MP-MRM blocks with standard convolution blocks. Bilinear interpolation replaces transposed convolutions. It uses four feature resolutions (16, 32, 64 and 128 filters), skip connections, two 3 × 3 convolutions with batch normalization and ReLU in each block, and a 1 × 1 output convolution. The network is trained from scratch.

</details>

<details>
<summary>🧩 U-Net — strong spatial baseline</summary>

Following the burned area mapping approach of Mancilla-Wulff et al. (2023), the implementation adapts U-Net to 10-band Sentinel-2 inputs and uses a ResNet-34 encoder. Multi-resolution skip connections fuse spatial detail with deep semantic features. The decoder progressively restores the original image resolution using nearest-neighbor upsampling and a 3 × 3 segmentation head.

</details>

<details>
<summary>🧩 DeepLabV3+ — multiscale context</summary>

Following Chen et al. (2018), DeepLabV3+ combines a ResNet-34 backbone with dilated convolution and Atrous Spatial Pyramid Pooling (ASPP). The output stride is 16. The decoder upsamples ASPP features by a factor of four, fuses a low-level encoder skip connection, and restores the input grid using a 1 × 1 head and further upsampling.

</details>

<details>
<summary>🧩 U-Net++ — dense multiscale feature fusion</summary>

Following Zhou et al. (2018, 2020), U-Net++ replaces conventional skip connections with nested, densely connected decoder pathways. This improves progressive fusion between encoder and decoder features across spatial scales. The implementation uses ResNet-34, ten nested decoder nodes, nearest-neighbor upsampling and a 3 × 3 segmentation head.

</details>

<details>
<summary>🧩 Prithvi-EO-2.0 — geospatial foundation model transfer</summary>

The [Prithvi-EO-2.0-300M-BurnScars checkpoint](https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-300M-BurnScars) builds on a Vision Transformer pretrained using NASA Harmonized Landsat and Sentinel-2 (HLS) imagery. BurnMaker restores the released burn scar segmentation checkpoint and adapts its decoder and segmentation head, keeping the transformer encoder frozen.

The model divides an image into 16 × 16 pixel tokens, processes them through 24 transformer blocks and uses four feature levels to reconstruct a dense segmentation output. The frozen encoder and its band normalization preserve the pretrained representation, while the trainable decoder and head adapt it to the project's 10 m imagery.

The wrapper selects B2, B3, B4, B8A, B11 and B12 and applies the checkpoint-specific normalization before adding a singleton time dimension.

```text
Public input          [B, 10, 256, 256]
Internal input        [B,  6, 1, 256, 256]
Original logits       [B,  2, 256, 256]
Unified binary logit  [B,  1, 256, 256]
```

If the original model returns two logits, BurnMaker computes the burned logit minus the unburned logit. Its sigmoid equals the burned class probability from the original two-class softmax.

</details>

## Training and optimization

### Masked hybrid loss

All models optimize a combination of binary cross entropy (BCE) and soft intersection over union (IoU):

$$
\mathcal{L} = 0.5\mathcal{L}_{\mathrm{BCE}} + 0.5\mathcal{L}_{\mathrm{IoU}}.
$$

For predicted probabilities $p_i$, reference labels $y_i$ and validity mask $v_i$, the soft IoU term is:

$$
\mathcal{L}_{\mathrm{IoU}} =
1 - \frac{\sum_i v_i p_i y_i + \epsilon}
{\sum_i v_i(p_i+y_i-p_i y_i) + \epsilon}.
$$

BCE is calculated using logits for numerical stability. The validity mask excludes cloud-affected observations, invalid reference data and padding. Fully invalid samples do not contribute to optimization. Metrics use the accumulated confusion matrix rather than averaging the IoU of individual patches.

### Hyperparameters

| Parameter | Setting |
| :--- | :--- |
| Optimizer | AdamW |
| Batch size | 4 |
| Maximum training epochs | 100 |
| Initial learning rate | 0.0001 |
| Weight decay | 0.0001 |
| Learning rate scheduler | ReduceLROnPlateau |
| Monitoring metric | Validation IoU |
| Scheduler patience / factor | 5 epochs / 0.5 |
| Minimum learning rate | 0.000001 |
| Early stopping patience | 15 epochs |
| Gradient clipping | Maximum norm of 1.0 |
| Loss weights | BCE 0.5, IoU 0.5 |

Random horizontal and vertical flips and rotations are applied consistently to imagery, masks and reference labels during training. Validation and test imagery are not augmented. The maximum epoch count is a training cap; the checkpoint with the highest validation IoU is retained independently of the final epoch.

## Evaluation

Evaluation uses the reserved test events, which are not used for checkpoint selection. Global pixel metrics aggregate true positives, false positives, false negatives and true negatives over valid pixels. Event-level macro metrics weight each fire equally.

$$
\mathrm{IoU}=\frac{TP}{TP+FP+FN},\qquad
\mathrm{F1}=\frac{2TP}{2TP+FP+FN}
$$
$$
\mathrm{Precision}=\frac{TP}{TP+FP},\qquad
\mathrm{Recall}=\frac{TP}{TP+FN},\qquad
\mathrm{Accuracy}=\frac{TP+TN}{TP+TN+FP+FN}
$$

| Model | IoU | F1 | Precision | Recall | Accuracy |
| :--- | ---: | ---: | ---: | ---: | ---: |
| U-Net | 0.73 | 0.84 | **0.86** | 0.82 | **0.96** |
| U-Net++ | 0.70 | 0.82 | **0.86** | 0.80 | 0.95 |
| DeepLabV3+ | **0.74** | **0.85** | 0.85 | **0.85** | **0.96** |
| BurntNet | 0.68 | 0.81 | 0.83 | 0.80 | 0.95 |
| Prithvi | 0.66 | 0.79 | 0.81 | 0.78 | 0.94 |

Results are computed over 247 independent test events at a threshold of 0.5 and rounded to two decimal places. Bold marks the highest displayed score per metric, including ties. DeepLabV3+ achieves the best IoU, F1, and recall; U-Net and U-Net++ tie for the highest precision; and U-Net and DeepLabV3+ tie for the highest accuracy. BurntNet has the smallest parameter footprint. 


<details>
<summary>🌲 Interpretation of representative fire examples</summary>

The four representative fires illustrate the influence of surrounding land cover. All five models achieved approximately 0.96 F1 at Pine Gulch, Colorado, and 0.90 to 0.96 at MOC, California, where burned surfaces are contrasted against surrounding vegetation.

At Gravel Pit, Minnesota, U-Net, U-Net++ and DeepLabV3+ achieved F1 values of approximately 0.88 to 0.92, while Burnt-Net and Prithvi achieved 0.60 and 0.65. Gravel Pit and Bourbonais Creek, Kansas, contain agricultural fields that can resemble burned areas in false-color composites. The observed commission errors in these landscapes are consistent with spectral confusion between fire-related vegetation loss and harvested or fallow fields.

MTBS fire perimeters may enclose vegetation that remained unburned. Consequently, apparent omission errors within the perimeter can reflect a difference between the mapped fire extent and the spectrally observable burned surface.

</details>

## ENVI deployment

### 🚀 Quick start


> 🗺️ **New to ENVI?** Our story map walks through the ENVI application step by step in its tutorial section: [Wildfire in the US](https://storymaps.arcgis.com/stories/656c630501c1428e91773b12b87f9f98).

Users who only want to predict wildfire perimeters do not need to install PyTorch, TerraTorch or recreate the training dataset.

1. Download one of the five ONNX files from [BurnMaker Releases](https://github.com/wendycks/BurnMaker/releases).
2. Download the shared [preprocessor](envi/preprocessor.py) and [postprocessor](envi/postprocessor.py).
3. Prepare a suitable harmonized Sentinel-2 Level-2A GeoTIFF with exactly ten spectral bands on a common 10 m grid, in the order listed in the spectral band table.
4. Open ENVI with the Deep Learning extension.

### Configure the model

Open **Configure ONNX Model** in ENVI.

| Field | Value |
| :--- | :--- |
| Input model | Selected `<model>_T0.onnx` |
| Input preprocessor | `preprocessor.py` |
| Input postprocessor | `postprocessor.py` |
| Model type | Pixel Segmentation |
| Architecture | Selected architecture |
| Model name | BurnMaker – selected architecture |
| Model author | BurnMakers |
| Model version | 1.0.0 |
| Number of bands | 10 |
| Image width / height | 256 / 256 |
| Class names (in order) | Unburned, Burned |
| Output model | `<model>_T0.envi.onnx` |

For overlapping predictions, the research sliding window used an effective stride of 128 pixels (50% overlap); a 64-pixel margin on each tile edge corresponds to this retained interior stride when the ENVI implementation uses cropping margins. Match the overlap convention of the installed ENVI version. See the [official ENVI configuration tutorial](https://www.nv5geospatialsoftware.com/docs/ENVIDeepLearningTutorialConfigureONNX.html).

<details>
<summary>⚙️ Tensor contracts and preprocessing</summary>

| Stage | Shape | Representation |
| :--- | :--- | :--- |
| ENVI input | (1, 256, 256, 10) | NHWC reflectance |
| ONNX input | (1, 10, 256, 256) | NCHW float32 reflectance |
| ONNX output | (1, 1, 256, 256) | NCHW burned probability |
| ENVI postprocessor output | (1, 256, 256, 2) | NHWC class probabilities |

The preprocessor supports raw reflectance digital numbers and prepared reflectance. The automatic mode evaluates the maximum finite input value: values above 1 are interpreted as digital numbers and divided by 10,000, whereas values at or below 1 are retained. Values are clipped to [0, 1], and nonfinite values are replaced with zero. Band names are used for reordering when supplied; otherwise the documented order is required.

The scale heuristic is applied to individual tiles. For radiometrically consistent processing, use the adapter's explicit `raw` or `scaled` mode when the input units are known. Harmonization must be ensured before inference; the adapter does not correct the original Sentinel-2 processing baseline offset.

The postprocessor converts burned probability $p$ into two probabilities, $1-p$ and $p$, and transposes them to NHWC. A second sigmoid or softmax must not be applied.

**SCL is not supplied to the deployed model.** Unlike the masked training and evaluation workflow, standalone ENVI inference without a separate quality mask can classify cloudy and shadowed pixels. Select suitable observations or apply an independently prepared validity mask to the output. Zeroing invalid reflectance alone does not enforce output NoData.

</details>

### Pixel classification

Use **Deep Learning Pixel Classification** with the configured model and the ten-band raster. Generate the class activation or probability raster as supported by the installed ENVI workflow, and inspect the burned class. Apply the default probability threshold of 0.5 to produce a binary burnt area mask.

### Polygon generation

Convert the burned class to a vector layer using the available ENVI raster-to-vector or class activation polygon tools. The expected output products are a burned probability raster, a binary mask and a georeferenced perimeter.

## 📦 Example Dataset and Model Predictions

[Download the BurnMaker example dataset](https://github.com/wendycks/BurnMaker/releases/download/v1.0.0/BurnMaker_examples.zip)

The example dataset contains five Sentinel-2 scenes representing different
landscape conditions and wildfire characteristics across the United States.

### Available wildfire events

| Fire | State | Event ID | Purpose |
| :--- | :--- | :--- | :--- |
| Pine Gulch | Colorado | `CO3933610852620200731` | Model comparison |
| Gravel Pit | Minnesota | `MN4770309629020200521` | Model comparison |
| MOC | California | `CA3780512029420200820` | Model comparison |
| Bourbonais Creek | Kansas | `KS3919209595820201118` | Model comparison |
| First Point | Florida | `FLFirstPoint20260212` | ENVI tutorial |

The original filenames follow the convention:
`<event_id>_t0_<acquisition_date>.tif`

### 🔍 Reproducing the model comparison

Pine Gulch, Gravel Pit, MOC and Bourbonais Creek are independent test
events used to illustrate model performance across different landscape
conditions, including forested and agricultural environments.

For each event, the archive includes predictions from all five models:

- BurntNet
- U-Net
- DeepLabV3+
- U-Net++
- Prithvi-EO-2.0

### Available outputs

| Output | Description |
| :--- | :--- |
| Input imagery | Ten-band Sentinel-2 surface reflectance GeoTIFF |
| False color composite | Spectral visualization of burned areas and surrounding vegetation |
| Probability raster | Predicted burn probability between 0 and 1, excluding NoData pixels |
| Binary mask | Burned and unburned classification using a probability threshold of 0.5 |
| Refined binary mask | Classification after spatial noise removal and hole filling |
| Raw perimeter | Vector boundary generated directly from the predicted burn mask |
| Refined perimeter | Spatially refined wildfire boundary |
| MTBS reference perimeter | Reference geometry for spatial comparison |
| JSON metadata | Information associated with the prediction outputs |

### 🛰️ ENVI Tutorial: First Point Fire

The First Point Fire in Florida, ignited on February 12, 2026,
demonstrates the application of BurnMaker to a wildfire without
an available MTBS reference perimeter in our dataset.

The Sentinel-2 image acquired on February 18, 2026, is provided
without precomputed predictions, allowing users to generate their
own wildfire perimeter.

Refer to the [ENVI Application](#envi-application) section for
the tutorial on model configuration, pixel classification and
polygon generation.


All samples (GeoTIFF) contains ten Harmonized Sentinel-2 Level-2A spectral
bands on a common 10 m spatial grid. They are compatible with the five pretrained ONNX models and the shared ENVI processing adapters.
| Band order | Sentinel-2 band |
| --- | --- |
| 1 | B2 |
| 2 | B3 |
| 3 | B4 |
| 4 | B5 |
| 5 | B6 |
| 6 | B7 |
| 7 | B8 |
| 8 | B8A |
| 9 | B11 |
| 10 | B12 |


## 🛰️ Example Application: Pine Gulch Fire, Colorado

The 2020 Pine Gulch Fire demonstrates the complete BurnMaker workflow, from multispectral satellite imagery to automated wildfire perimeter delineation using a single post-containment Sentinel-2 observation.

### 1. Multispectral input preparation

![Pine Gulch spectral inputs](assets/pine_gulch_spectral.png)

*False-color composite (SWIR2, NIR, Red) and ten Sentinel-2 spectral bands standardized to a 10 m spatial grid. The yellow boundary represents the original MTBS reference perimeter.*

### 2. From pixel prediction to wildfire perimeter

![Pine Gulch prediction workflow](assets/pine_gulch_workflow.png)

*DeepLabV3+ prediction workflow: continuous burn probability, binary classification, spatial refinement and final wildfire perimeter overlaid on Sentinel-2 imagery.*

### 3. Model performance at Pine Gulch

![Pine Gulch model performance](assets/pine_gulch_performance.png)

*All five architectures achieved F1 scores of approximately 0.96 and IoU values ranging from 0.92 to 0.93, demonstrating strong spatial agreement with the MTBS reference perimeter.*

### 4. Performance across contrasting landscapes

![Comparison across four wildfire events](assets/fire_comparison.png)

*Comparison of five segmentation architectures across Bourbonais Creek (Kansas), Pine Gulch (Colorado), Gravel Pit (Minnesota) and MOC (California).*

### Try BurnMaker yourself

1. Download a sample Sentinel-2 image.
2. Select a pretrained ONNX model from [GitHub Releases](https://github.com/wendycks/BurnMaker/releases).
3. Follow the [ENVI deployment instructions](#envi-deployment).
4. Generate a burned area map and wildfire perimeter.

> 🔥 No model retraining, pre-fire imagery or programming expertise is required for ENVI deployment.

## Reproduce the training workflow

<details>
<summary>🛠️ Install the Python environment</summary>

Clone the repository:

```bash
git clone https://github.com/wendycks/BurnMaker.git
cd BurnMaker

conda create -n burnmaker python=3.12 pip -y
conda activate burnmaker

python -m pip install torch==2.5.1 torchvision==0.20.1 \
    --index-url https://download.pytorch.org/whl/cu118

python -m pip install -r requirements.txt
python -m pip check
```

The documented research environment uses Python 3.12, PyTorch 2.5.1 with CUDA 11.8, NumPy 2.2.6, segmentation-models-pytorch 0.6.0, TerraTorch 1.2.16, ONNX 1.18.0 and ONNX Runtime 1.20.1. The existing cluster environment passed dependency consistency checks; installation on a new machine should be validated against its driver and platform.

</details>

<details>
<summary>📁 Configure data paths</summary>

Supply the original MTBS shapefile (or zipped shapefile) with matching `event_id` attributes, and the preassigned image partitions:

```text
S2_images/
├── Train/
├── Val/
└── Test/

pretrained/
└── prithvi_burnscars/
    ├── burn_scars_config.yaml
    └── Prithvi_EO_V2_300M_BurnScars.pt
```

Set the project root and reference path in `config.py` for your local data. The input filenames follow `<event_id>_t0_<YYYY-MM-DD>.tif`. Preserve the fire event partitioning. The official Prithvi files are available from the [released model repository](https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-300M-BurnScars); the configuration and checkpoint must correspond to the same released model.

</details>

<details>
<summary>🧪 Verify, train, evaluate and export</summary>

```bash
# Dataset and reference alignment
python config.py
python dataset.py

# Model architecture and loss verification
python models.py --model all --experiment T0 --gpu 0
python train.py --verify-losses
python metrics.py

# Smoke test
python train.py --model burntnet --experiment T0 --gpu 0 --smoke-test

# Full training
python train.py --model all --experiment T0 --epochs 100 --gpu 0

# Evaluate validation-selected models on the independent test partition
python evaluate.py --model all --experiment T0 --gpu 0

# Export five verified ONNX models
python export_onnx.py --model all --threads 8
```

Checkpoints are stored under the configured `MODEL_DIR`, with one validation-selected `best_model.pth` per architecture and T0 experiment. Use trusted local checkpoints for evaluation and export. The exporter checks the ONNX input/output interface, finite probability range, numerical agreement with PyTorch, and class prediction agreement using a representative validation patch and synthetic inputs. The output consists of five ONNX files and an export README documenting verification results.

</details>

## Scope and future work

BurnMaker delineates observable post-fire burned areas rather than active fire progression, instantaneous flame extent or burn severity. Its probability maps are model estimates, not direct measurements of subpixel burned fraction. Differences in vegetation, agricultural land use, terrain and elapsed time since containment influence the spectral visibility of fire effects.

Future work will investigate topographic and ecological covariates, compare Sentinel-2 performance with Landsat and other sensor missions, and evaluate transferability across continental and global wildfire environments.

## Team and acknowledgements

Developed by Team **BurnMakers**, seven Purdue University-affiliated researchers contributing complementary backgrounds to the ASPRS 2026 GeoChallenge. We acknowledge the Copernicus Sentinel-2 mission, Google Earth Engine, MTBS, NIFC, the IBM–NASA Prithvi initiative, and the model and software developers whose work supports this project.

Verify the applicable model and data redistribution terms before distributing third-party weights or imagery. The repository's final licensing terms will be specified separately.

## References and resources

- [Seydi, S. T., Hasanlou, M., & Chanussot, J. (2022). Burnt-Net: Wildfire burned area mapping with single post-fire Sentinel-2 data and deep learning morphological neural network. *Ecological Indicators*, 140, 108999.](https://doi.org/10.1016/j.ecolind.2022.108999)
- [Mancilla-Wulff, I., et al. (2023). Two Scalable Approaches for Burned-Area Mapping Using U-Net and Landsat Imagery.](https://arxiv.org/abs/2311.17368)
- [Chen, L.-C., et al. (2018). Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation. *ECCV*.](https://arxiv.org/abs/1802.02611)
- [Zhou, Z., et al. (2018). UNet++: A Nested U-Net Architecture for Medical Image Segmentation.](https://doi.org/10.1007/978-3-030-00889-5_1)
- [Zhou, Z., et al. (2020). UNet++: Redesigning Skip Connections to Exploit Multiscale Features in Image Segmentation. *IEEE Transactions on Medical Imaging*.](https://doi.org/10.1109/TMI.2019.2959609)
- [Szwarcman, D., et al. (2024). Prithvi-EO-2.0: A Versatile Multi-Temporal Foundation Model for Earth Observation Applications.](https://arxiv.org/abs/2412.02732)
- [IBM-NASA Geospatial. Prithvi-EO-2.0-300M-BurnScars model card and checkpoint.](https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-300M-BurnScars)
- [Google Earth Engine: Harmonized Sentinel-2 Level-2A surface reflectance.](https://developers.google.com/earth-engine/datasets/catalog/COPERNICUS_S2_SR_HARMONIZED)
- [Monitoring Trends in Burn Severity (MTBS).](https://www.mtbs.gov/)
- [ENVI Deep Learning: Configure ONNX Model tutorial.](https://www.nv5geospatialsoftware.com/docs/ENVIDeepLearningTutorialConfigureONNX.html)

