"""Join and verify release assets without extracting or loading model weights."""
import argparse
import csv
import hashlib
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent


def manifest(filename):
    entries = {}
    for line in (ROOT / filename).read_text(encoding="utf8").splitlines():
        digest, name = line.split("  ", 1)
        if Path(name).name != name or name in entries:
            raise ValueError(name)
        entries[name] = digest
    return entries


def check(handle, expected, label, output=None):
    sha = hashlib.sha256()
    size = 0
    while block := handle.read(1024 * 1024):
        sha.update(block)
        size += len(block)
        if output is not None:
            output.write(block)
    if sha.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {label}")
    return size


def restore(folder, version="20261215"):
    suffix = "" if version == "20261215" else "_" + version
    parts = manifest(f"PARTS{suffix}_SHA256.txt")
    with (ROOT / f"ARTIFACTS{suffix}.csv").open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    for name, digest in manifest(f"RELEASE{suffix}_SHA256.txt").items():
        archive = folder / name
        if not archive.exists():
            volumes = sorted(p for p in parts if p.startswith(name + ".part"))
            if not volumes:
                raise FileNotFoundError(archive)
            with archive.open("xb") as dest:
                try:
                    for part in volumes:
                        with (folder / part).open("rb") as src:
                            check(src, parts[part], part, dest)
                except BaseException:
                    dest.close()
                    archive.unlink()
                    raise
        with archive.open("rb") as src:
            check(src, digest, name)
        expected = {r["path"]: r for r in rows if r["release_file"] == name}
        with ZipFile(archive) as z:
            if sorted(z.namelist()) != sorted(expected):
                raise ValueError(f"Unexpected archive contents in {name}")
            for path, row in expected.items():
                with z.open(path) as member:
                    if check(member, row["sha256"], path) != int(row["bytes"]):
                        raise ValueError(path)
        print(f"Verified {name} and {len(expected)} members")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--snapshot", choices=["20261215", "20261216", "20261217"], default="20261215")
    args = parser.parse_args()
    restore(args.folder, args.snapshot)
