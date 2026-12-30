"""Generate held-out builds from text, image or both and score them.

Each source row is generated from scratch in empty space with its first
caption, its first image view, or both, and compared with the build itself.
Interrupted runs continue from the results already written.
"""

import argparse
import json
import pathlib

import numpy as np

from cobbleflow import bundle, evaluation, voxel
from cobbleflow.download import fetch_model
from cobbleflow.image import load_images
from cobbleflow.sampling import Sampler, Settings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sources",
        type=pathlib.Path,
        required=True,
        help="JSONL: path, captions and optional images, as for prepare.py",
    )
    parser.add_argument("--bundle", type=pathlib.Path)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=evaluation.MODES,
        help="Default: text, plus image and both for an upgraded bundle",
    )
    parser.add_argument("--limit", type=int, help="Use only the first rows")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--structure-steps", type=int, default=30)
    parser.add_argument("--material-steps", type=int, default=30)
    parser.add_argument("--guidance", type=float, default=5.0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--image-encoder", help="Local path or hub id of the bundle's image encoder"
    )
    args = parser.parse_args()
    with args.sources.open() as lines:
        rows = [json.loads(line) for line in lines if line.strip()]
    rows = rows[: args.limit]
    sampler = Sampler(args.bundle or fetch_model(), args.device, args.image_encoder)
    with_images = sampler.manifest["model"].get("image_encoder") is not None
    modes = args.modes or (evaluation.MODES if with_images else ("text",))
    if not with_images and set(modes) != {"text"}:
        parser.error("image modes need an upgraded bundle")
    settings = Settings(args.structure_steps, args.material_steps, args.guidance)
    blocks = evaluation.block_ids(sampler.schema.states)
    args.output.mkdir(parents=True, exist_ok=True)
    results = args.output / "results.jsonl"
    done = []
    if results.exists():
        with results.open() as lines:
            done = [json.loads(line) for line in lines if line.strip()]
    finished = {(row["path"], row["mode"]) for row in done}
    root = args.sources.resolve().parent
    with results.open("a") as out:
        for i, row in enumerate(rows):
            pending = [m for m in modes if (row["path"], m) not in finished]
            if not pending:
                continue
            tensor = voxel.decode(bundle.local_path(root, row["path"]).read_bytes())
            mapping = np.array(
                [sampler.schema.normalize_input(state) for state in tensor.palette],
                dtype=np.int64,
            )
            arrays = evaluation.case(mapping[tensor.array()], args.seed + i)
            image = None
            if set(pending) != {"text"}:
                if not row.get("images"):
                    raise ValueError(f"row has no images: {row['path']}")
                image = load_images([bundle.local_path(root, row["images"][0])])[0]
            for mode in pending:
                result = sampler.generate(
                    arrays["before"],
                    arrays["edit"],
                    arrays["observed"],
                    row["captions"][0] if mode != "image" else "",
                    seed=args.seed + i,
                    settings=settings,
                    image=image if mode != "text" else None,
                )
                entry = dict(
                    path=row["path"],
                    mode=mode,
                    metrics=evaluation.score(
                        result, arrays["target"], arrays["edit"], blocks
                    ),
                )
                out.write(json.dumps(entry) + "\n")
                out.flush()
                done.append(entry)
            print(f"{i + 1}/{len(rows)} {row['path']}", flush=True)
    summary = evaluation.summarize(done)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for mode, values in summary.items():
        print(
            f"{mode}: iou {values['iou']:.3f}, block {values['block']:.3f}, "
            f"state {values['state']:.3f}, exact {values['exact']:.3f} "
            f"({values['builds']} builds)"
        )


if __name__ == "__main__":
    main()
