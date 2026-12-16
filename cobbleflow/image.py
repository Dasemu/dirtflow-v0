"""Frozen image patch-token features for optional image conditioning."""

import hashlib
import pathlib
from typing import Any, cast

import torch
import transformers

# The top-level lazy name requires torchvision in transformers 5.13; the PIL
# backend selected below does not.
from transformers.models.auto.image_processing_auto import AutoImageProcessor

from .bundle import same_encoder


def fingerprint(model: torch.nn.Module) -> str:
    """Hashes parameter names, dtypes, shapes and bytes, independent of location."""
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        value = value.detach().cpu().contiguous()
        digest.update(f"{name}:{value.dtype}:{tuple(value.shape)}\n".encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def load_images(paths: list[pathlib.Path]) -> list[Any]:
    """Reads RGB images with Pillow, which transformers' vision backend requires."""
    from PIL import Image

    images = []
    for path in paths:
        with Image.open(path) as image:
            images.append(image.convert("RGB"))
    return images


class ImageEncoder:
    """A transformers vision model whose last hidden state gives [N,C] tokens.

    `name` is a local directory or hub id. Images are resized to a square of
    `image_size` pixels without cropping; it defaults to the processor's crop
    size and must be a multiple of the patch size.
    """

    def __init__(
        self,
        name: str,
        device: str,
        image_size: int | None = None,
        revision: str | None = None,
    ) -> None:
        self.processor = AutoImageProcessor.from_pretrained(
            name, revision=revision, backend="pil"
        )
        self.model = (
            cast(Any, transformers.AutoModel)
            .from_pretrained(name, revision=revision, dtype=torch.float32)
            .to(device)
            .eval()
            .requires_grad_(False)
        )
        config = self.model.config
        if image_size is None:
            image_size = int(self.processor.crop_size["height"])
        if image_size < 1 or image_size % config.patch_size:
            raise ValueError(
                f"image size must be a positive multiple of {config.patch_size}"
            )
        self.device = device
        self.image_size = image_size
        self.identity = dict(
            name=name,
            revision=getattr(config, "_commit_hash", None) or revision,
            channels=int(config.hidden_size),
            image_size=image_size,
            sha256=fingerprint(self.model),
        )

    def check(self, expected: dict) -> None:
        """Rejects an encoder that differs from the one a model was built for."""
        if self.identity["channels"] != expected["channels"]:
            raise ValueError(
                f"image encoder width {self.identity['channels']} differs from "
                f"the model's {expected['channels']}"
            )
        if not same_encoder(self.identity, expected):
            raise ValueError("image encoder weights or resolution differ from bundle")

    @torch.no_grad()
    def encode(self, images: list[Any]) -> torch.Tensor:
        """Returns last-hidden-state tokens [B,N,C] for PIL images or HWC arrays."""
        size = self.image_size
        pixels = self.processor(
            images=images,
            size={"height": size, "width": size},
            do_center_crop=False,
            return_tensors="pt",
        )["pixel_values"]
        return self.model(pixel_values=pixels.to(self.device)).last_hidden_state
