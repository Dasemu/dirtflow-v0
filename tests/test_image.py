import dataclasses

import numpy as np
import pytest
import torch

from cobbleflow.image import ImageEncoder, load_images
from cobbleflow.objectives import MODALITY_DROPOUT, conditioning, modality


def test_encoder_tokens_and_identity(image_encoder_dir, tmp_path):
    encoder = ImageEncoder(str(image_encoder_dir), "cpu")
    assert encoder.image_size == 28
    path = tmp_path / "view.png"
    from PIL import Image

    Image.fromarray(np.full((30, 50, 4), 200, np.uint8)).save(path)
    images = load_images([path]) + [np.zeros((20, 20, 3), np.uint8)]
    tokens = encoder.encode(images)
    assert tokens.shape == (2, 1 + 4 + 4, 16) and not tokens.requires_grad
    identity = encoder.identity
    assert identity["channels"] == 16 and identity["image_size"] == 28
    again = ImageEncoder(str(image_encoder_dir), "cpu", image_size=28)
    assert again.identity["sha256"] == identity["sha256"]
    assert ImageEncoder(str(image_encoder_dir), "cpu", 42).encode(images).shape[1] == 14
    encoder.check(identity)
    with pytest.raises(ValueError, match="width 16 differs"):
        encoder.check(identity | dict(channels=12))
    with pytest.raises(ValueError, match="weights or resolution"):
        encoder.check(identity | dict(sha256="0" * 64))
    with pytest.raises(ValueError, match="multiple of 14"):
        ImageEncoder(str(image_encoder_dir), "cpu", 30)


def test_example_validates_image_tokens(example):
    dataclasses.replace(example, image=torch.randn(9, 16)).validate(4)
    for image in (torch.randn(2, 9, 16), torch.zeros(0, 16), torch.ones(9, 16).long()):
        with pytest.raises(ValueError, match="image features"):
            dataclasses.replace(example, image=image).validate(4)
    image = torch.randn(9, 16)
    image[0, 0] = torch.inf
    with pytest.raises(ValueError, match="image features"):
        dataclasses.replace(example, image=image).validate(4)


def test_modality_dropout_modes_and_context_lengths(example, image_models):
    assert sum(MODALITY_DROPOUT.values()) == pytest.approx(1)
    projection = image_models.structure_image
    with torch.no_grad():
        projection.weight.normal_()
    image = dataclasses.replace(example, image=torch.randn(9, 16))
    expected = dict(unconditional=(7, False), text=(7, True), image=(16, False))
    expected["both"] = (16, True)
    for draw, mode in ((0.05, "unconditional"), (0.2, "text"), (0.5, "image")) + (
        (0.95, "both"),
    ):
        assert modality(draw) == mode
        cond = conditioning(image, torch.tensor(draw), projection)
        length, has_text = expected[mode]
        assert cond.shape == (1, length, 12)
        text = example.text if has_text else example.null_text
        assert torch.equal(cond[0, :7], text)
        if length > 7:
            torch.testing.assert_close(cond[0, 7:], projection(image.image))
    for draw in (0.05, 0.5):
        cond = conditioning(example, torch.tensor(draw), projection)
        assert torch.equal(cond[0], example.text if draw >= 0.1 else example.null_text)
    with pytest.raises(ValueError, match="no projection"):
        conditioning(image, torch.tensor(0.5), None)


def test_zero_initialized_image_tokens_measure_attention_dilution(image_models):
    """Zero tokens carry no values but take attention weight from the text."""
    for name in ("structure_image", "blockstate_image"):
        projection = getattr(image_models, name)
        assert not projection.weight.any() and not projection.bias.any()
    torch.manual_seed(0)
    text = torch.randn(1, 7, 12)
    tokens = image_models.structure_image(torch.randn(1, 9, 16))
    assert not tokens.any()
    x, time = torch.randn(1, 32, 2, 2, 2), torch.tensor([500.0])
    flow = image_models.structure_flow.eval()
    with torch.no_grad():
        alone = flow(x, time, text)
        joint = flow(x, time, torch.cat((text, tokens), 1))
    deviation = float((joint - alone).norm() / alone.norm())
    # About 0.1 for this random model; exact equality would need attention changes
    assert 0 < deviation < 0.5
