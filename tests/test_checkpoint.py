import json
import pathlib
import subprocess
import sys

import numpy as np
import pytest
import torch

from cobbleflow import bundle, checkpoint
from cobbleflow.data import Dataset
from cobbleflow.sampling import Sampler, Settings
from cobbleflow.schema import Schema


@pytest.fixture
def model_dir(tmp_path, models):
    root = tmp_path / "bundle"
    root.mkdir()
    states = [
        "minecraft:air",
        "dirtflow:unknown",
        "minecraft:oak_planks",
        "minecraft:stone",
    ]
    (root / "registry.json").write_text(
        json.dumps(dict(format="dirtflow-blockstate-vocab", version=1, states=states))
    )
    entries = [
        dict(state=name, is_air=name.endswith(":air"), default=True)
        for name in (states[0], states[2], states[3])
    ]
    (root / "schema.json").write_text(
        json.dumps(
            dict(
                format="dirtflow-game-state-schema",
                version=1,
                minecraft_version="1.21.11",
                states=entries,
            )
        )
    )
    np.savez(root / "mapping.npz", output_to_global=np.array([0, 2, 3], dtype=np.int64))
    (root / "clip").mkdir()
    for name in ("config.json", "vocab.json", "merges.txt", "model.safetensors"):
        (root / "clip" / name).write_text("{}")
    (root / "clip-manifest.json").write_text(
        json.dumps(
            dict(files={p.name: bundle.sha256(p) for p in (root / "clip").iterdir()})
        )
    )
    torch.save(dict(modules=models.module_states()), root / "weights.pt")
    manifest = dict(
        format=bundle.FORMAT,
        version=1,
        weight_set="stage1-ema+stage2-live",
        module_weight_sets=dict.fromkeys(bundle.STAGE1, "ema")
        | dict.fromkeys(bundle.STAGE2, "live"),
        model=models.config,
        modules=dict.fromkeys(bundle.STAGE1 + bundle.STAGE2, "weights.pt"),
        assets=dict(
            registry="registry.json",
            schema="schema.json",
            mapping="mapping.npz",
            text_encoder="clip",
            clip_manifest="clip-manifest.json",
        ),
        inference_policy=dict(
            editable_confidence="zero_normalized_editable",
            parameter_storage="float32",
            position_frequencies="native_float32",
        ),
    )
    manifest["files"] = {
        p.relative_to(root).as_posix(): bundle.sha256(p)
        for p in root.rglob("*")
        if p.is_file()
    }
    (root / "bundle.json").write_text(json.dumps(manifest))
    return root


def test_bundle_load_includes_encoder_and_frequencies(model_dir, models):
    loaded, schema, manifest = checkpoint.load_bundle(model_dir)
    assert len(schema.states) == 4
    for name, value in models.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[name], value)
    assert loaded.blockstate_flow.pos_embedder.freqs.device.type == "cpu"
    assert not any(p.requires_grad for p in loaded.parameters())
    assert (
        manifest["inference_policy"]["editable_confidence"]
        == "zero_normalized_editable"
    )


def test_schema_defaults_air_and_unknown(model_dir):
    manifest = bundle.validate_bundle(model_dir)
    schema = Schema.load(model_dir, manifest["assets"])
    assert schema.normalize_input("stone") == 3
    assert schema.normalize_input("minecraft:air") == 0
    assert schema.normalize_input("minecraft:stone[bad=property]") == 1
    assert schema.normalize_input("unregistered") == 1


def test_export_roundtrip_and_stage_ownership(model_dir, models, tmp_path):
    state = {
        name: {
            key: value.clone()
            for key, value in getattr(models, name).state_dict().items()
        }
        for name in ("structure_flow", "structure_extra", "context_encoder")
    }
    state["structure_flow"]["out_layer.bias"].add_(2)
    path = tmp_path / "trained.pt"
    torch.save(
        dict(
            format="dirtflow-training",
            stage="structure",
            model_config=models.config,
            bundle_sha256=bundle.sha256(model_dir / "bundle.json"),
            ema=state,
        ),
        path,
    )
    output = tmp_path / "export"
    checkpoint.export_bundle(model_dir, output, structure=path)
    loaded, _, _ = checkpoint.load_bundle(output)
    torch.testing.assert_close(
        loaded.structure_flow.out_layer.bias, models.structure_flow.out_layer.bias + 2
    )
    torch.testing.assert_close(
        loaded.ss_encoder.input_layer.weight, models.ss_encoder.input_layer.weight
    )
    torch.testing.assert_close(loaded.embedding.weight, models.embedding.weight)
    with pytest.raises(FileExistsError):
        checkpoint.export_bundle(model_dir, output)


def test_bundle_rejects_changed_bytes(model_dir):
    (model_dir / "weights.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        checkpoint.load_bundle(model_dir)


@pytest.mark.parametrize(
    "relative", ["../secret", "/tmp/secret", "C:/secret", "..\\secret", ""]
)
def test_bundle_rejects_escaping_paths(tmp_path, relative):
    with pytest.raises(ValueError):
        bundle.local_path(tmp_path, relative)


def test_atomic_checkpoint_failure_preserves_previous(tmp_path, monkeypatch):
    path = tmp_path / "checkpoint.pt"
    checkpoint.save_atomic(path, dict(value=torch.tensor([1])))

    def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(torch, "save", fail)
    with pytest.raises(OSError, match="disk full"):
        checkpoint.save_atomic(path, dict(value=2))
    assert torch.load(path, weights_only=True)["value"].item() == 1
    assert not path.with_suffix(".pt.tmp").exists()


@pytest.mark.parametrize("problem", ["missing", "shape", "nonfinite", "mapping"])
def test_export_rejects_incompatible_updates(model_dir, models, tmp_path, problem):
    state = {k: v.clone() for k, v in models.categorical_head.state_dict().items()}
    if problem == "missing":
        state.pop("class_bias")
    elif problem == "shape":
        state["class_bias"] = torch.zeros(100)
    elif problem == "nonfinite":
        state["class_bias"][0] = torch.nan
    else:
        state["output_to_global"][1] = 1
    output = tmp_path / "invalid"
    with pytest.raises(ValueError):
        checkpoint.write_bundle(model_dir, output, {"categorical_head": state}, "test")
    assert not output.exists()


def test_train_resume_and_export_commands(model_dir, example, tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    archive = data / "example.npz"
    np.savez(
        archive,
        **{
            name: getattr(example, name).numpy()
            for name in ("before", "target", "edit", "observed", "text", "null_text")
        },
    )
    index = data / "index.jsonl"
    index.write_text(
        json.dumps(
            dict(
                path=archive.name,
                sha256=bundle.sha256(archive),
                task="completion",
                prompt="a wall",
            )
        )
    )
    manifest = bundle.validate_bundle(model_dir)
    assets = {
        key: manifest["files"][manifest["assets"][key]]
        for key in ("registry", "schema", "mapping", "clip_manifest")
    }
    (data / "metadata.json").write_text(json.dumps(dict(assets=assets)))
    config = tmp_path / "config.py"
    config.write_text(
        "from cobbleflow.training import Config\n"
        "def get_config():\n"
        "    return Config(presentations=4, batch_size=2, warmup=0, "
        'optimizer="adamw", precision="fp32", replay_initial=0, replay_final=0)\n'
    )
    root = pathlib.Path(__file__).resolve().parents[1]
    output = tmp_path / "run"
    command = [
        sys.executable,
        str(root / "train.py"),
        "--config",
        str(config),
        "--bundle",
        str(model_dir),
        "--data",
        str(index),
        "--output",
        str(output),
        "--device",
        "cpu",
    ]
    subprocess.run(command + ["--max-updates", "1"], check=True, cwd=tmp_path)
    saved = output / "checkpoint.pt"
    assert torch.load(saved, weights_only=True)["presentations"] == 2
    subprocess.run(command + ["--resume", str(saved)], check=True, cwd=tmp_path)
    exported = tmp_path / "exported"
    subprocess.run(
        [
            sys.executable,
            str(root / "export.py"),
            "--bundle",
            str(model_dir),
            "--structure",
            str(saved),
            "--output",
            str(exported),
        ],
        check=True,
        cwd=tmp_path,
    )
    _, _, result = checkpoint.load_bundle(exported)
    assert result["source_snapshot"] == "research-export"


IDENTITY = dict(name="tiny", revision=None, channels=16, image_size=28, sha256="ab")


class FakeText:
    def encode(self, prompts):
        generator = torch.Generator().manual_seed(len(prompts[0]))
        return torch.randn(len(prompts), 7, 12, generator=generator)


class FakeImage:
    def encode(self, images):
        return torch.randn(len(images), 9, 16, generator=torch.Generator())


def sampler_for(root):
    sampler = Sampler.__new__(Sampler)
    sampler.root, sampler.device = root, torch.device("cpu")
    sampler.models, sampler.schema, sampler.manifest = checkpoint.load_bundle(root)
    sampler.text, sampler.image, sampler.image_encoder = FakeText(), FakeImage(), None
    return sampler


def material_canvas():
    before = np.zeros((64, 64, 64), np.int64)
    edit = np.zeros((64, 64, 64), bool)
    edit[28:36, 28:36, 28:36] = True
    observed = np.zeros_like(edit)
    observed[24:40, 24:40, 24:40] = True
    before[30:34, 30:32, 30:34] = 2
    return before, edit, observed


def rewrite(root, change):
    manifest = json.loads((root / "bundle.json").read_text())
    change(manifest)
    (root / "bundle.json").write_text(json.dumps(manifest))


@pytest.fixture
def image_dir(model_dir, tmp_path):
    output = tmp_path / "image-bundle"
    checkpoint.upgrade_bundle(model_dir, output, IDENTITY | dict(extra=1))
    return output


def test_upgrade_adds_zero_image_projections(model_dir, image_dir, models):
    loaded, _, manifest = checkpoint.load_bundle(image_dir)
    assert manifest["version"] == bundle.IMAGE_VERSION
    assert manifest["model"]["image_encoder"] == IDENTITY
    assert manifest["modules"]["structure_image"] == "image.pt"
    assert manifest["module_weight_sets"]["blockstate_image"] == "live"
    assert loaded.structure_image.weight.shape == (12, 16)
    assert not loaded.blockstate_image.weight.any()
    for name, value in models.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[name], value)
    original, _, _ = checkpoint.load_bundle(model_dir)
    assert original.structure_image is None and original.stage_modules("materials") == (
        "blockstate_flow",
        "blockstate_extra",
        "embedding",
        "categorical_head",
    )
    with pytest.raises(ValueError, match="already has image"):
        checkpoint.upgrade_bundle(image_dir, image_dir.parent / "again", IDENTITY)
    with pytest.raises(FileExistsError):
        checkpoint.upgrade_bundle(model_dir, image_dir, IDENTITY)


@pytest.mark.parametrize(
    "problem", ["version", "identity", "ownership", "width", "bytes", "v1-encoder"]
)
def test_image_bundle_validation_is_strict(model_dir, image_dir, problem):
    root = image_dir
    if problem == "version":
        rewrite(root, lambda m: m.update(version=1))
    elif problem == "identity":
        rewrite(root, lambda m: m["model"]["image_encoder"].pop("sha256"))
    elif problem == "ownership":
        rewrite(root, lambda m: m["modules"].pop("blockstate_image"))
    elif problem == "width":
        rewrite(root, lambda m: m["model"]["image_encoder"].update(channels=8))
    elif problem == "bytes":
        (root / "image.pt").write_bytes(b"changed")
    else:
        root = model_dir
        rewrite(root, lambda m: m["model"].update(image_encoder=IDENTITY))
    with pytest.raises((ValueError, RuntimeError)):
        checkpoint.load_bundle(root)


def test_export_trains_image_projection(image_dir, image_models, tmp_path):
    manifest = bundle.validate_bundle(image_dir)
    names = image_models.stage_modules("materials")
    assert names[-1] == "blockstate_image"
    state = {
        name: {
            k: v.clone() for k, v in getattr(image_models, name).state_dict().items()
        }
        for name in names
    }
    state["blockstate_image"]["weight"].fill_(0.5)
    path = tmp_path / "materials.pt"
    torch.save(
        dict(
            format="dirtflow-training",
            stage="materials",
            model_config=manifest["model"],
            bundle_sha256=bundle.sha256(image_dir / "bundle.json"),
            modules=state,
        ),
        path,
    )
    output = tmp_path / "export"
    checkpoint.export_bundle(image_dir, output, materials=path)
    loaded, _, result = checkpoint.load_bundle(output)
    assert result["version"] == bundle.IMAGE_VERSION
    assert (loaded.blockstate_image.weight == 0.5).all()
    assert not loaded.structure_image.weight.any()
    del state["blockstate_image"]
    torch.save(
        dict(
            format="dirtflow-training",
            stage="materials",
            model_config=manifest["model"],
            bundle_sha256=bundle.sha256(image_dir / "bundle.json"),
            modules=state,
        ),
        path,
    )
    with pytest.raises(ValueError, match="incomplete"):
        checkpoint.export_bundle(image_dir, tmp_path / "partial", materials=path)


def test_sampling_with_and_without_image(model_dir, image_dir):
    before, edit, observed = material_canvas()
    args = dict(task="material_only", settings=Settings(2, 2, 5.0))
    text = sampler_for(model_dir).generate(before, edit, observed, "a wall", **args)
    sampler = sampler_for(image_dir)
    assert np.array_equal(
        sampler.generate(before, edit, observed, "a wall", **args), text
    )
    image = np.zeros((20, 20, 3), np.uint8)
    result = sampler.generate(before, edit, observed, "", image=image, **args)
    assert result.shape == (64, 64, 64)
    assert np.array_equal(result[~edit], before[~edit])
    with pytest.raises(ValueError, match="upgraded bundle"):
        sampler_for(model_dir).generate(before, edit, observed, "", image=image, **args)


def test_prepare_encodes_optional_images(
    model_dir, image_encoder_dir, tmp_path, monkeypatch
):
    from PIL import Image

    # prepare.py is a top-level script, not an installed module
    monkeypatch.syspath_prepend(str(pathlib.Path(__file__).resolve().parents[1]))
    import prepare
    from cobbleflow import voxel
    from cobbleflow.image import ImageEncoder

    identity = ImageEncoder(str(image_encoder_dir), "cpu").identity
    attention = dict(use_attention_mask=False)
    rewrite(model_dir, lambda m: m["model"].update(text_encoder=attention))
    upgraded = tmp_path / "upgraded"
    # A local copy can stand in for the recorded hub id and revision
    recorded = identity | dict(name="hub/id", revision="0123abc")
    checkpoint.upgrade_bundle(model_dir, upgraded, recorded)
    sources = tmp_path / "sources"
    (sources / "views").mkdir(parents=True)
    rows = []
    for i in range(2):
        tensor = voxel.Tensor(
            (0, 0, 0), (2, 2, 2), ["minecraft:air", "stone"], [i], [1]
        )
        (sources / f"{i}.voxel").write_bytes(voxel.encode(tensor))
        rows.append(dict(path=f"{i}.voxel", captions=["a block"]))
    for view in range(3):
        Image.new("RGB", (40, 30), (view * 80, 0, 0)).save(
            sources / "views" / f"{view}.png"
        )
    rows[1]["images"] = [f"views/{view}.png" for view in range(3)]
    (sources / "list.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    monkeypatch.setattr(prepare, "TextEncoder", lambda *args: FakeText())
    for name, extra in (("plain", []), ("image", ["--image-encoder"])):
        if extra:
            extra.append(str(image_encoder_dir))
        command = ["prepare.py", "--sources", str(sources / "list.jsonl")]
        command += ["--bundle", str(upgraded), "--device", "cpu"]
        command += ["--output", str(tmp_path / name), *extra]
        monkeypatch.setattr(sys, "argv", command)
        prepare.main()
    plain = json.loads((tmp_path / "plain" / "metadata.json").read_text())
    metadata = json.loads((tmp_path / "image" / "metadata.json").read_text())
    assert "image_encoder" not in plain
    assert bundle.same_encoder(metadata["image_encoder"], identity)
    for i in range(2):
        with np.load(tmp_path / "image" / f"{i:07d}.npz") as archive:
            assert ("image" in archive) == (i == 1)
            if i == 1:
                assert archive["image"].shape == (3, 9, 16)
                assert archive["image"].dtype == np.float16
        with np.load(tmp_path / "plain" / f"{i:07d}.npz") as archive:
            assert sorted(archive) == ["source", "text"]
    manifest = bundle.validate_bundle(upgraded)
    assets = {
        key: manifest["files"][manifest["assets"][key]]
        for key in ("registry", "schema", "mapping", "clip_manifest")
    }
    data = Dataset(tmp_path / "image" / "index.jsonl", 4, assets, identity)
    assert any(data.sample(seed).image is not None for seed in range(8))


def test_upgrade_command(model_dir, image_encoder_dir, tmp_path):
    root = pathlib.Path(__file__).resolve().parents[1]
    output = tmp_path / "upgraded"
    command = [sys.executable, str(root / "upgrade.py"), "--bundle", str(model_dir)]
    command += ["--image-encoder", str(image_encoder_dir), "--image-size", "28"]
    subprocess.run(command + ["--output", str(output)], check=True, cwd=tmp_path)
    loaded, _, manifest = checkpoint.load_bundle(output)
    encoder = manifest["model"]["image_encoder"]
    assert encoder["channels"] == 16 and encoder["image_size"] == 28
    assert loaded.blockstate_image.weight.shape == (12, 16)
