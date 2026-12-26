#!/usr/bin/env python3
"""Profile-guided optimization build for tlottie-cli.

Collects an LLVM profile from representative animations, then rebuilds the
CLI with `-Cprofile-use`. Measured ~15% faster on a synthetic corpus, almost
all of it from PGO alone: the span kernels are already runtime-dispatched, so
`-Ctarget-cpu=native` adds nothing by itself (opt in with --native if you
want it anyway).

Usage:
    python tools/pgo.py [--size 64,128,320,720] [--frames 60] [--native] \\
        [--features cli] path/to/*.json

The instrumented build goes to `.pgo/target`; the final PGO binary replaces
`target/release/tlottie-cli`. Re-running a plain `cargo build` afterwards
rebuilds the normal non-PGO binary.
"""

from __future__ import annotations

import argparse
import glob
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROFILE_DIR = ROOT / ".pgo"


def run(cmd: list[str], *, env: dict[str, str] | None = None) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def find_llvm_profdata() -> Path:
    sysroot = subprocess.run(["rustc", "--print", "sysroot"], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()
    version = subprocess.run(["rustc", "-vV"], cwd=ROOT, check=True, capture_output=True, text=True).stdout
    host = next(line.split(": ", 1)[1].strip() for line in version.splitlines() if line.startswith("host:"))
    exe = "llvm-profdata.exe" if os.name == "nt" else "llvm-profdata"
    candidate = Path(sysroot) / "lib" / "rustlib" / host / "bin" / exe
    if candidate.is_file():
        return candidate
    found = shutil.which("llvm-profdata")
    if found:
        return Path(found)
    sys.exit("llvm-profdata not found; run `rustup component add llvm-tools`")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+", help="representative Lottie JSON files to profile on")
    parser.add_argument("--size", default="64,128,320,720", help="comma-separated square render sizes (default: 64,128,320,720)")
    parser.add_argument("--frames", type=int, default=60, help="frames rendered per file and size (default: 60)")
    parser.add_argument("--features", default="cli", help="cargo features for tlottie-cli (default: cli)")
    parser.add_argument("--native", action="store_true", help="also pass -Ctarget-cpu=native")
    args = parser.parse_args()

    files = [Path(f).resolve() for f in args.files]
    for f in files:
        if not f.is_file():
            sys.exit(f"no such file: {f}")
    sizes = [int(s) for s in args.size.split(",") if s.strip()]
    if not sizes or any(s <= 0 for s in sizes):
        sys.exit("--size expects positive integers")

    profdata_tool = find_llvm_profdata()
    raw_dir = PROFILE_DIR / "raw"
    if raw_dir.exists():
        shutil.rmtree(raw_dir)
    raw_dir.mkdir(parents=True)

    native = " -Ctarget-cpu=native" if args.native else ""

    # 1. Instrumented build in a private target dir so `target/` keeps the
    #    final artifact and the two builds never share cached objects.
    env = dict(os.environ)
    env["RUSTFLAGS"] = f"-Cprofile-generate={raw_dir.as_posix()}{native}"
    env["CARGO_TARGET_DIR"] = (PROFILE_DIR / "target").as_posix()
    run(["cargo", "build", "--release", "--features", args.features], env=env)

    exe_name = "tlottie-cli.exe" if os.name == "nt" else "tlottie-cli"
    instrumented = PROFILE_DIR / "target" / "release" / exe_name

    # 2. Exercise the instrumented binary on the corpus.
    for f in files:
        for size in sizes:
            run([str(instrumented), "bench", str(f), str(size), str(args.frames)], env=dict(os.environ, CARGO_TARGET_DIR=env["CARGO_TARGET_DIR"]))

    raw = sorted(glob.glob(str(raw_dir / "*.profraw")))
    if not raw:
        sys.exit("no .profraw files were produced; did the bench runs fail?")
    merged = PROFILE_DIR / "merged.profdata"

    # 3. Merge and rebuild with the profile.
    run([str(profdata_tool), "merge", "-o", str(merged), *raw])
    env["RUSTFLAGS"] = f"-Cprofile-use={merged.as_posix()}{native}"
    env.pop("CARGO_TARGET_DIR", None)
    run(["cargo", "build", "--release", "--features", args.features], env=env)

    print(f"\nPGO build done: {(ROOT / 'target' / 'release' / exe_name)}")
    print(f"profile: {merged}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
