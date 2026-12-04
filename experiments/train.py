"""Refit all 32 specialists from one seed's offline corpus and package the stage router."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

from rvs.training import fit


def train(corpus, output, method):
    output.parent.mkdir(exist_ok=True, parents=True)
    with (
        ZipFile(corpus) as source,
        NamedTemporaryFile(dir=output.parent, delete=False) as temp,
    ):
        path = Path(temp.name)
        try:
            manifest = json.loads(source.read("manifest.json"))
            with ZipFile(temp, "w") as checkpoint:
                for name in ("routing.npz", "identify.npz"):
                    checkpoint.writestr(name, source.read(name))
                for index, (level, record) in enumerate(manifest.items()):
                    model = fit(source, record["shards"], method)
                    reference = "bc" if method == "rvs" and not record["positive"] else method
                    if sha256(model).hexdigest() != record["models"][reference]:
                        raise ValueError(f"Model differs from archived fit for {level} ({method})")
                    checkpoint.writestr(f"{index}.npz", model)
            temp.close()
            path.replace(output)
        finally:
            path.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", choices=(3601, 3602, 3603), type=int, default=3601)
    parser.add_argument("--method", choices=("rvs", "double_q", "bc"), default="rvs")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or Path(f"build/{args.method}-{args.seed}.pt")
    train(Path(f"datasets/seed-{args.seed}.zip"), output, args.method)
    print(f"Verified and saved 32 specialists in {output}")
