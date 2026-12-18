# -*- coding: utf-8 -*-
"""
ASPRS 2026 GeoChallenge - Burnmakers
Module: models.py

Purpose:
    Define segmentation architectures for Sentinel-2
    fire perimeter detection from a single T0 observation.

Architectures:
    1. BurntNetPilot
    2. U-Net
    3. DeepLabV3+
    4. U-Net++
    5. Prithvi EO 2.0 300M BurnScars

"""


# %% 01. Import libraries

import gc
import argparse

import config as cfg

import torch
import torch.nn as nn
import torch.nn.functional as F

import segmentation_models_pytorch as smp

from config import (
    MODEL_NAMES,
    NUM_CLASSES,
    BASE_CHANNELS,
    ENCODER_NAME,
    ENCODER_WEIGHTS,
    N_BANDS,
    PATCH_SIZE,
    RANDOM_SEED,
)


# %% 02. Basic convolution block

class ConvBlock(nn.Module):
    """
    Sequential convolution block for spatial feature
    extraction.

    Parameters
    ----------
    in_channels : int
        Number of input feature channels.

    out_channels : int
        Number of output feature channels.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
    ) -> None:

        super().__init__()

        self.block = nn.Sequential(

            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),

            nn.BatchNorm2d(out_channels),

            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),

            nn.BatchNorm2d(out_channels),

            nn.ReLU(inplace=True),
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:

        return self.block(x)


# %% 03. Decoder block

class DecoderBlock(nn.Module):
    """
    Upsample decoder features and combine them with
    corresponding encoder features.

    """

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
    ) -> None:

        super().__init__()

        self.conv = ConvBlock(
            in_channels + skip_channels,
            out_channels,
        )

    def forward(
        self,
        x: torch.Tensor,
        skip: torch.Tensor,
    ) -> torch.Tensor:

        x = F.interpolate(
            x,
            size=skip.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        x = torch.cat(
            [x, skip],
            dim=1,
        )

        return self.conv(x)


# %% 04. BurntNetPilot architecture

class BurntNetPilot(nn.Module):
    """
    Lightweight encoder and decoder architecture
    for binary fire segmentation.

    Parameters
    ----------
    in_channels : int
        Number of spectral input channels.

    num_classes : int
        Number of output segmentation channels.

    base_channels : int
        Initial convolution feature width.

    """

    def __init__(
        self,
        in_channels: int,
        num_classes: int = 1,
        base_channels: int = 16,
    ) -> None:

        super().__init__()

        b = base_channels

        # %% Encoder

        self.encoder1 = ConvBlock(
            in_channels,
            b,
        )

        self.encoder2 = ConvBlock(
            b,
            b * 2,
        )

        self.encoder3 = ConvBlock(
            b * 2,
            b * 4,
        )

        self.pool = nn.MaxPool2d(
            kernel_size=2,
            stride=2,
        )

        # %% Bottleneck

        self.bottleneck = ConvBlock(
            b * 4,
            b * 8,
        )

        # %% Decoder

        self.decoder3 = DecoderBlock(
            in_channels=b * 8,
            skip_channels=b * 4,
            out_channels=b * 4,
        )

        self.decoder2 = DecoderBlock(
            in_channels=b * 4,
            skip_channels=b * 2,
            out_channels=b * 2,
        )

        self.decoder1 = DecoderBlock(
            in_channels=b * 2,
            skip_channels=b,
            out_channels=b,
        )

        # %% Segmentation head

        self.output_head = nn.Conv2d(
            b,
            num_classes,
            kernel_size=1,
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """
        Execute encoder, bottleneck and decoder.

        Returns
        -------
        torch.Tensor
            Raw segmentation logits [B, 1, H, W].
        """

        # Encoder feature extraction.

        e1 = self.encoder1(x)

        e2 = self.encoder2(
            self.pool(e1)
        )

        e3 = self.encoder3(
            self.pool(e2)
        )

        # Bottleneck representation.

        bottleneck = self.bottleneck(
            self.pool(e3)
        )

        # Decoder feature reconstruction.

        d3 = self.decoder3(
            bottleneck,
            e3,
        )

        d2 = self.decoder2(
            d3,
            e2,
        )

        d1 = self.decoder1(
            d2,
            e1,
        )

        # IMPORTANT: No sigmoid activation here.

        return self.output_head(d1)


# %% 05. Prithvi BurnScars architecture

class PrithviBurnScarsWrapper(nn.Module):
    """Adapt the released BurnScars model to the project interface.

    Input:  [B, 10, H, W], reflectance already scaled to 0-1.
    Output: [B, 1, H, W], raw binary logits.
    """

    def __init__(self) -> None:
        super().__init__()

        import yaml
        from terratorch.models.encoder_decoder_factory import EncoderDecoderFactory

        with cfg.PRITHVI_CONFIG_PATH.open("r", encoding="utf-8") as file:
            official = yaml.safe_load(file)

        model_config = official["model"]["init_args"]
        model_args = dict(model_config["model_args"])
        data_args = official["data"]["init_args"]

        expected_bands = (
            "BLUE", "GREEN", "RED", "NIR_NARROW", "SWIR_1", "SWIR_2"
        )
        if tuple(data_args["output_bands"]) != expected_bands:
            raise ValueError("Unexpected official BurnScars band order.")
        if tuple(model_args["backbone_bands"]) != expected_bands:
            raise ValueError("Backbone and normalization band order differ.")
        if model_args["num_classes"] != 2:
            raise ValueError("Expected the original two-class head.")
        if model_config["class_names"] != ["Not burned", "Burn scar"]:
            raise ValueError("Unexpected official class order.")
        if (cfg.PRITHVI_UNBURNED_CLASS, cfg.PRITHVI_BURNED_CLASS) != (0, 1):
            raise ValueError("BurnScars class indices must be 0 and 1.")
        if tuple(cfg.PRITHVI_BAND_INDICES) != (0, 1, 2, 7, 8, 9):
            raise ValueError("Unexpected Sentinel-2 band indices.")
        if cfg.PRITHVI_NUM_FRAMES != 1:
            raise ValueError("BurnScars requires one temporal observation.")

        means = torch.tensor(data_args["means"], dtype=torch.float32)
        stds = torch.tensor(data_args["stds"], dtype=torch.float32)
        if means.numel() != 6 or stds.numel() != 6:
            raise ValueError("Expected six normalization statistics.")
        if not torch.isfinite(means).all() or not torch.isfinite(stds).all():
            raise ValueError("Nonfinite normalization statistics.")
        if not (stds > 0).all():
            raise ValueError("Normalization standard deviations must be positive.")

        # Buffers move with the model and are included in project checkpoints.
        self.register_buffer("band_indices", torch.tensor(
            cfg.PRITHVI_BAND_INDICES, dtype=torch.long
        ))
        self.register_buffer("band_mean", means.reshape(1, 6, 1, 1))
        self.register_buffer("band_std", stds.reshape(1, 6, 1, 1))

        # Construct the exact architecture without downloading the base weights.
        # The full local segmentation checkpoint is loaded immediately below.
        model_args["backbone_pretrained"] = False
        self.model = EncoderDecoderFactory().build_model(
            task="segmentation", **model_args
        )
        self._load_official_weights()
        self._configure_trainable_parameters()
        self.train(self.training)

    def _load_official_weights(self) -> None:
        """Restore every checkpoint tensor using strict matching."""
        checkpoint = torch.load(
            cfg.PRITHVI_CHECKPOINT_PATH,
            map_location="cpu",
            weights_only=True,
        )
        weights = checkpoint.get("state_dict", checkpoint)
        cleaned = {}
        for key, value in weights.items():
            parts = key.split(".")
            if parts[0] == "model":
                parts = parts[1:]
            # NOTE: Older TerraTorch checkpoints may contain a timm prefix.
            parts = [part for part in parts if part != "_timm_module"]
            name = ".".join(parts)
            if name in cleaned:
                raise RuntimeError(f"Duplicate checkpoint key: {name}")
            cleaned[name] = value

        # IMPORTANT: Never silently accept missing or unexpected weights.
        self.model.load_state_dict(cleaned, strict=True)
        print("[OK] Complete BurnScars checkpoint restored (strict=True).")

    def _configure_trainable_parameters(self) -> None:
        """Freeze all components, then enable the selected training modules."""
        self.model.requires_grad_(False)
        self.model.decoder.requires_grad_(cfg.PRITHVI_TRAIN_DECODER)
        self.model.head.requires_grad_(cfg.PRITHVI_TRAIN_HEAD)

        encoder = self.model.encoder
        n = cfg.PRITHVI_UNFREEZE_LAST_N_BLOCKS
        if not cfg.PRITHVI_FREEZE_ENCODER:
            encoder.requires_grad_(True)
        elif n > 0:
            blocks = getattr(encoder, "blocks", None)
            if blocks is None or n > len(blocks):
                raise ValueError("Cannot identify the requested encoder blocks.")
            for block in list(blocks)[-n:]:
                block.requires_grad_(True)

        if not any(p.requires_grad for p in self.model.parameters()):
            raise ValueError("Prithvi has no trainable parameters.")

        # NOTE: The learned feature pyramid (neck) remains frozen, matching
        # the successful decoder-only diagnostic (15,597,442 trainable).

    def train(self, mode: bool = True) -> "PrithviBurnScarsWrapper":
        """Keep frozen modules in evaluation mode during model training."""
        super().train(mode)
        if mode:
            for module in self.model.children():
                if not any(p.requires_grad for p in module.parameters()):
                    module.eval()
            if cfg.PRITHVI_FREEZE_ENCODER:
                self.model.encoder.eval()
                n = cfg.PRITHVI_UNFREEZE_LAST_N_BLOCKS
                if n > 0:
                    for block in list(self.model.encoder.blocks)[-n:]:
                        block.train(True)
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Select bands, normalize, add time dimension and return logits."""
        if x.ndim != 4 or x.shape[1] != 10:
            raise ValueError("Prithvi expects [B, 10, H, W] T0 input.")

        # NOTE: Dataset already divides reflectance by 10000.
        image = x.index_select(1, self.band_indices).float()
        image = ((image - self.band_mean) / self.band_std).unsqueeze(2)
        output = self.model(image)
        logits = output if isinstance(output, torch.Tensor) else output.output

        if logits.ndim != 4 or logits.shape[1] != 2:
            raise RuntimeError(f"Unexpected BurnScars logits: {logits.shape}")

        # sigmoid(z1 - z0) equals softmax([z0, z1]) for class 1.
        binary = logits[:, 1:2].float() - logits[:, 0:1].float()
        if binary.shape[-2:] != x.shape[-2:]:
            raise RuntimeError("Prithvi output does not match input grid.")
        return binary


# %% 06. Unified model factory

def build_model(
    model_name: str,
    in_channels: int,
    num_classes: int = NUM_CLASSES,
) -> nn.Module:
    """
    Initialize the requested segmentation architecture.

    Parameters
    ----------
    model_name : str
        burntnet, unet, deeplabv3plus, unetpp or prithvi.

    in_channels : int
        Number of input spectral channels.

    num_classes : int
        Number of segmentation output channels.

    Returns
    -------
    nn.Module
        Initialized PyTorch segmentation model.

    """

    model_name = model_name.lower()

    if model_name not in MODEL_NAMES:

        raise ValueError(
            f"Unknown architecture: {model_name}. "
            f"Available models: {MODEL_NAMES}"
        )

    # IMPORTANT: Official models use ten Sentinel-2 bands and one binary head.
    if in_channels != 10 or num_classes != 1:
        raise ValueError("T0 models require 10 input channels and 1 output channel.")

    # NOTE: Common encoder settings for SMP models.

    common_parameters = {
        "encoder_name": ENCODER_NAME,
        "encoder_weights": ENCODER_WEIGHTS,
        "in_channels": in_channels,
        "classes": num_classes,
        "activation": None,
    }

    # %% 06.1 Custom lightweight CNN

    if model_name == "burntnet":

        model = BurntNetPilot(
            in_channels=in_channels,
            num_classes=num_classes,
            base_channels=BASE_CHANNELS,
        )

    # %% 06.2 U-Net

    elif model_name == "unet":

        model = smp.Unet(
            **common_parameters
        )

    # %% 06.3 DeepLabV3+

    elif model_name == "deeplabv3plus":

        model = smp.DeepLabV3Plus(
            **common_parameters,
            encoder_output_stride=16,
        )

    # %% 06.4 U-Net++

    elif model_name == "unetpp":

        model = smp.UnetPlusPlus(
            **common_parameters
        )

    # %% 06.5 Prithvi BurnScars
    elif model_name == "prithvi":
        model = PrithviBurnScarsWrapper()

    else:
        raise ValueError(f"Architecture not implemented: {model_name}")

    return model


# %% 07. Initialize T0 model

def create_model(
    model_name: str,
    experiment: str,
) -> nn.Module:
    """
    Initialize a segmentation model for the official T0 imagery.

    NOTE: Keep the experiment argument for checkpoint and script compatibility.

    Parameters
    ----------
    model_name : str
        Segmentation architecture identifier.

    experiment : str
        T0 (single post-containment observation).

    Returns
    -------
    nn.Module
        Model with the appropriate input channels.
    """

    if experiment != "T0":
        raise ValueError(f"Unsupported experiment: {experiment}. Expected T0.")

    return build_model(
        model_name=model_name,
        in_channels=N_BANDS,
        num_classes=NUM_CLASSES,
    )


# %% 08. Model parameter statistics

def count_parameters(
    model: nn.Module,
) -> dict[str, int]:
    """
    Calculate total and trainable model parameters.
    """

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    return {
        "total": total_parameters,
        "trainable": trainable_parameters,
        "nontrainable": (
            total_parameters
            - trainable_parameters
        ),
    }


# %% 09. Model forward verification

def verify_model(
    model_name: str,
    experiment: str,
    device: torch.device,
) -> dict:
    """
    Verify model initialization, forward computation
    and output dimensions.

    """

    torch.manual_seed(RANDOM_SEED)

    model = create_model(
        model_name,
        experiment,
    ).to(device)

    model.eval()

    in_channels = N_BANDS

    # NOTE: Batch size 1 reduces memory consumption
    #       during functional testing.

    x = torch.rand(
        1,
        in_channels,
        PATCH_SIZE,
        PATCH_SIZE,
        device=device,
        dtype=torch.float32,
    )

    with torch.inference_mode():

        logits = model(x)

        probabilities = torch.sigmoid(logits)

    expected_shape = (
        1,
        NUM_CLASSES,
        PATCH_SIZE,
        PATCH_SIZE,
    )

    # IMPORTANT: Segmentation output must match
    #            the reference raster dimensions.

    if tuple(logits.shape) != expected_shape:

        raise RuntimeError(
            f"Unexpected output shape: "
            f"{tuple(logits.shape)}"
        )

    if not torch.isfinite(logits).all().item():

        raise RuntimeError(
            "Nonfinite model outputs detected."
        )

    parameters = count_parameters(model)

    result = {
        "model": model_name,

        "experiment": experiment,

        "input_shape": tuple(x.shape),

        "output_shape": tuple(logits.shape),

        "parameters": parameters["total"],

        "trainable_parameters": (
            parameters["trainable"]
        ),

        "probability_min": (
            probabilities.min().item()
        ),

        "probability_max": (
            probabilities.max().item()
        ),

        "status": "OK",
    }

    # NOTE: Release memory between model tests.

    del x
    del logits
    del probabilities
    del model

    gc.collect()

    if device.type == "cuda":

        torch.cuda.empty_cache()

    return result


# %% 10. Main verification workflow

def main() -> None:
    """
    Verify selected supported model configurations.

    Outputs:
        Model parameter counts.
        Input and output tensor dimensions.
        Model initialization status.
    """

    parser = argparse.ArgumentParser(description="Verify segmentation models")
    parser.add_argument("--model", choices=[*MODEL_NAMES, "all"], default="all")
    # NOTE: Retain the existing CLI. Both options select the same T0 experiment.
    parser.add_argument("--experiment", choices=("T0", "all"), default="T0")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()

    # NOTE: Limit CPU threads for functional testing.
    torch.set_num_threads(4)

    device = torch.device(
        f"cuda:{args.gpu}"
        if torch.cuda.is_available() and not args.cpu
        else "cpu"
    )

    print("=" * 75)
    print("ASPRS 2026 GEOCHALLENGE")
    print("STEP 05: MODEL VERIFICATION")
    print("=" * 75)

    print(f"[INFO] Device: {device}")

    print(
        f"[INFO] PyTorch: "
        f"{torch.__version__}"
    )

    print(
        f"[INFO] Encoder: "
        f"{ENCODER_NAME}"
    )

    print(
        f"[INFO] Encoder weights: "
        f"{ENCODER_WEIGHTS}"
    )

    results = []

    selected_models = MODEL_NAMES if args.model == "all" else (args.model,)
    configurations = [(name, "T0") for name in selected_models]

    for model_name, experiment in configurations:

        print("\n" + "-" * 60)

        print(
            f"[INFO] Model: {model_name}"
        )

        print(
            f"[INFO] Experiment: {experiment}"
        )

        result = verify_model(
            model_name=model_name,
            experiment=experiment,
            device=device,
        )

        results.append(result)

        print(
            f"Input shape:  "
            f"{result['input_shape']}"
        )

        print(
            f"Output shape: "
            f"{result['output_shape']}"
        )

        print(
            f"Parameters:   "
            f"{result['parameters']:,}"
        )

        print(
            f"Trainable:    "
            f"{result['trainable_parameters']:,}"
        )

        print("[OK] Forward verification passed.")

    # %% Final verification summary

    print("\n" + "=" * 75)

    print("MODEL VERIFICATION SUMMARY")

    print("=" * 75)

    print(
        f"{'Model':18s}"
        f"{'Experiment':12s}"
        f"{'Parameters':>15s}"
        f"{'Status':>10s}"
    )

    print("-" * 55)

    for result in results:

        print(
            f"{result['model']:18s}"
            f"{result['experiment']:12s}"
            f"{result['parameters']:15,d}"
            f"{result['status']:>10s}"
        )

    print(
        f"\n[OK] Verified configurations: "
        f"{len(results)}"
    )

    print("[OK] Selected model forward tests completed.")

    print("=" * 75)


# %% 11. Execute script

if __name__ == "__main__":

    main()
