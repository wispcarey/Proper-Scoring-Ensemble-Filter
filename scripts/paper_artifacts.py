#!/usr/bin/env python
"""Verify downloaded paper artifacts or package the locally prepared release."""

import argparse
import hashlib
import json
from pathlib import Path
import tarfile


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "experiments" / "artifacts.json"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def artifact_path(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()) or Path(name).is_absolute():
        raise ValueError(f"Artifact path must stay inside the repository: {name}")
    return path


def selected_files(manifest, bundle):
    if bundle == "all":
        return manifest["files"]
    return [entry for entry in manifest["files"] if entry["bundle"] == bundle]


def verify(root, entries, size_only=False):
    errors = []
    for entry in entries:
        path = artifact_path(root, entry["path"])
        if not path.is_file():
            errors.append(f"Missing: {entry['path']}")
        elif path.stat().st_size != entry["size_bytes"]:
            errors.append(f"Size mismatch: {entry['path']}")
        elif not size_only and sha256(path) != entry["sha256"]:
            errors.append(f"SHA256 mismatch: {entry['path']}")
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["list", "verify", "pack"])
    parser.add_argument("--bundle", default="all", choices=["all", "results", "lorenz63", "lorenz96", "doubling1d"])
    parser.add_argument("--root", type=Path, default=ROOT, help="Repository root containing downloaded data/ and save/.")
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--size-only", action="store_true", help="Fast presence/size check; does not verify content integrity.")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    entries = selected_files(manifest, args.bundle)
    if not entries:
        parser.error(f"No files in bundle {args.bundle!r}")
    if args.action == "list":
        for bundle in sorted({entry["bundle"] for entry in entries}):
            subset = [entry for entry in entries if entry["bundle"] == bundle]
            print(f"{bundle}: {len(subset)} files, {sum(entry['size_bytes'] for entry in subset) / 2**30:.3f} GiB")
        return
    errors = verify(args.root, entries, size_only=args.size_only)
    if errors:
        for error in errors:
            print(error)
        raise SystemExit(f"Artifact verification failed ({len(errors)} files). See docs/artifacts.md for downloads.")
    print(f"Verified {len(entries)} files ({'size only' if args.size_only else 'SHA256'}).")
    if args.action == "verify":
        return
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for bundle in sorted({entry["bundle"] for entry in entries}):
        subset = [entry for entry in entries if entry["bundle"] == bundle]
        destination = args.output_dir / f"psef-{bundle}-v1.tar.gz"
        if destination.exists():
            raise FileExistsError(f"Refusing to replace existing release archive: {destination}")
        partial = destination.with_suffix(destination.suffix + ".partial")
        try:
            with tarfile.open(partial, "w:gz", compresslevel=1) as archive:
                for entry in subset:
                    archive.add(artifact_path(args.root, entry["path"]), arcname=entry["path"], recursive=False)
            partial.rename(destination)
        finally:
            partial.unlink(missing_ok=True)
        checksum = sha256(destination)
        destination.with_suffix(destination.suffix + ".sha256").write_text(f"{checksum}  {destination.name}\n")
        print(f"Packed {destination.name}: {destination.stat().st_size / 2**30:.3f} GiB; SHA256 {checksum}")


if __name__ == "__main__":
    main()
