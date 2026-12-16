"""Add zero-initialized image projections to a text-only model bundle."""

import argparse
import pathlib

from cobbleflow import bundle, checkpoint
from cobbleflow.image import ImageEncoder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=pathlib.Path, required=True)
    parser.add_argument(
        "--image-encoder",
        default="facebook/dinov2-with-registers-large",
        help="Local path or hub id; its identity is recorded, not copied",
    )
    parser.add_argument("--revision", help="Hub revision of the image encoder")
    parser.add_argument(
        "--image-size", type=int, default=224, help="Square input resolution"
    )
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    bundle.validate_bundle(args.bundle)
    encoder = ImageEncoder(
        args.image_encoder, args.device, args.image_size, args.revision
    )
    checkpoint.upgrade_bundle(args.bundle, args.output, encoder.identity)
    print(args.output)


if __name__ == "__main__":
    main()
