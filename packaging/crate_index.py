#!/usr/bin/env python3
"""Add the packaged crate to a sparse registry index file.

The smartloop crate is published to a static Cargo registry under
dl.smartloop.ai/crates/ (see the publish job in .github/workflows/build.yml),
not to crates.io. A sparse registry is plain files: config.json, one index
file per crate (one JSON line per version) and the .crate archives. This
writes the index line for the crate `cargo package` just built, replacing any
line for the same version so retags re-publish cleanly.

    python3 packaging/crate_index.py target/package/smartloop-1.2.8.crate registry/

writes registry/sm/ar/smartloop and prints that path relative to registry/.

Another crate (e.g. the llama.cpp bindings, packaging/llama-cpp/package.sh)
is indexed from the `cargo metadata` it was packaged with:

    python3 packaging/crate_index.py llama-cpp-2-0.1.162-x.crate registry/ \
        --metadata llama-cpp-2-0.1.162-x.json
"""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path


def index_path(name: str) -> str:
    """The index file's path relative to the registry root."""
    name = name.lower()
    if len(name) <= 2:
        return f"{len(name)}/{name}"
    if len(name) == 3:
        return f"3/{name[0]}/{name}"
    return f"{name[:2]}/{name[2:4]}/{name}"


# This registry, as Cargo names it in a dependency's source.
SELF = os.environ.get("CARGO_REGISTRIES_SMARTLOOP_INDEX", "sparse+https://dl.smartloop.ai/crates/")


def dependency(dep: dict, path_is_self: bool = False) -> dict:
    source = dep.get("source") or ""
    if not source and dep.get("path") and path_is_self:
        # A sibling crate published to this registry alongside this one.
        source = "registry+" + SELF
    # cargo metadata names a git index `registry+<url>` and a sparse one
    # `sparse+<url>` (e.g. llama-cpp-2 from this registry itself).
    if not source.startswith(("registry+", "sparse+")):
        sys.exit(f"{dep['name']}: only registry dependencies can be published ({source or 'path'})")
    entry = {
        "name": dep["rename"] or dep["name"],
        "req": dep["req"],
        "features": dep["features"],
        "optional": dep["optional"],
        "default_features": dep["uses_default_features"],
        "target": dep["target"],
        "kind": dep["kind"] or "normal",
    }
    # Omitted means "this registry". The index names another registry by its
    # index URL: plain for a git index, with the `sparse+` prefix for a sparse one.
    registry = source.removeprefix("registry+")
    if registry != SELF:
        entry["registry"] = registry
    if dep["rename"]:
        entry["package"] = dep["name"]
    return entry


def _new_syntax(values: list) -> bool:
    return any(v.startswith("dep:") or "?/" in v for v in values)


def main() -> None:
    args = sys.argv[1:]
    metadata_file = None
    if len(args) == 4 and args[2] == "--metadata":
        metadata_file = Path(args[3])
        args = args[:2]
    if len(args) != 2:
        sys.exit(__doc__)
    crate, root = Path(args[0]), Path(args[1])

    if metadata_file:
        metadata = json.loads(metadata_file.read_text())
        name = crate.name.removesuffix(".crate")
        pkg = next(p for p in metadata["packages"] if f"{p['name']}-{p['version']}" == name)
    else:
        metadata = json.loads(
            subprocess.run(
                ["cargo", "metadata", "--no-deps", "--format-version", "1", "--locked"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout
        )
        pkg = next(p for p in metadata["packages"] if p["name"] == "smartloop")

    if crate.name != f"{pkg['name']}-{pkg['version']}.crate":
        sys.exit(f"{crate.name} doesn't match {pkg['name']} {pkg['version']}")

    entry = {
        "name": pkg["name"],
        "vers": pkg["version"],
        "deps": [dependency(d, path_is_self=metadata_file is not None) for d in pkg["dependencies"]],
        "cksum": hashlib.sha256(crate.read_bytes()).hexdigest(),
        "features": {k: v for k, v in pkg["features"].items() if not _new_syntax(v)},
        "yanked": False,
        "links": pkg["links"],
        "rust_version": pkg["rust_version"],
    }

    # Features using `dep:` / `?/` go in features2 with schema v2, so older
    # Cargo versions skip this entry instead of misreading it.
    features2 = {k: v for k, v in pkg["features"].items() if _new_syntax(v)}
    if features2:
        entry["features2"] = features2
        entry["v"] = 2

    index = root / index_path(pkg["name"])
    lines = []
    if index.exists():
        lines = [
            line
            for line in index.read_text().splitlines()
            if line.strip() and json.loads(line)["vers"] != entry["vers"]
        ]
    lines.append(json.dumps(entry, separators=(",", ":")))
    index.parent.mkdir(parents=True, exist_ok=True)
    index.write_text("\n".join(lines) + "\n")
    print(f"{pkg['name']} {pkg['version']}: {len(lines)} version(s) in the index", file=sys.stderr)
    print(index_path(pkg["name"]))


if __name__ == "__main__":
    main()
