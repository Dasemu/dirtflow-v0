"""Packs a few source rows and their files into a tar for the Colab smoke test.

Run it where the source list lives, then upload the tar to Google Drive:

    python make_sample.py --sources data/sources-train.jsonl --output sample.tar
"""

import argparse
import io
import json
import pathlib
import tarfile


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=pathlib.Path, required=True)
    parser.add_argument("--rows", type=int, default=200)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    args = parser.parse_args()
    with args.sources.open() as lines:
        rows = [json.loads(line) for line in lines if line.strip()]
    # Half pieces, half whole builds when the list has both, spread evenly;
    # a list of one kind gives all its rows up to the limit
    groups = [
        [row for row in rows if bool(row.get("fragment", False)) == flag]
        for flag in (False, True)
    ]
    chosen = []
    for group, other in zip(groups, reversed(groups)):
        count = min(len(group), args.rows // 2 if other else args.rows)
        chosen += (
            [group[i * len(group) // count] for i in range(count)] if count else []
        )
    if len(chosen) < 2:
        raise ValueError("the sample needs at least two rows")
    root = args.sources.resolve().parent
    with tarfile.open(args.output, "w") as tar:
        listing = "".join(json.dumps(row) + "\n" for row in chosen).encode()
        info = tarfile.TarInfo("sources.jsonl")
        info.size = len(listing)
        tar.addfile(info, io.BytesIO(listing))
        for row in chosen:
            for name in [row["path"], *row.get("images", [])]:
                tar.add(root / name, arcname=name)
    print(f"{args.output}: {len(chosen)} rows")


if __name__ == "__main__":
    main()
