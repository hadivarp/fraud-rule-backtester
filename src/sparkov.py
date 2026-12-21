"""Fetch the upstream generator at a pinned commit and run it.

No Kaggle account, no API key, no manual download. The generator is MIT
licensed public code; this script clones it, installs its two dependencies
into a throwaway virtualenv under vendor/, and runs it with a fixed seed.

Nothing in src/ imports Faker or numpy. They exist only inside that venv.
"""

import json
import subprocess
import sys
import time
from datetime import datetime, timezone

import config


def _run(cmd, **kw):
    print("  $", " ".join(str(c) for c in cmd), flush=True)
    return subprocess.run(cmd, check=True, **kw)


def clone_generator():
    repo = config.VENDOR / "Sparkov_Data_Generation"
    if (repo / ".git").exists():
        head = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            check=True, capture_output=True, text=True,
        ).stdout.strip()
        if head == config.GENERATOR_COMMIT:
            print(f"generator already at {head[:12]}")
            return repo
        print(f"generator at {head[:12]}, want {config.GENERATOR_COMMIT[:12]}; refetching")

    config.VENDOR.mkdir(parents=True, exist_ok=True)
    if not (repo / ".git").exists():
        _run(["git", "init", "-q", str(repo)])
        _run(["git", "-C", str(repo), "remote", "add", "origin", config.GENERATOR_REPO])
    _run(["git", "-C", str(repo), "fetch", "-q", "--depth", "1",
          "origin", config.GENERATOR_COMMIT])
    _run(["git", "-C", str(repo), "checkout", "-q", config.GENERATOR_COMMIT])

    head = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    if head != config.GENERATOR_COMMIT:
        raise SystemExit(f"generator checkout is {head}, expected {config.GENERATOR_COMMIT}")
    return repo


def ensure_venv(repo):
    """The generator's own dependencies, isolated from this project."""
    venv = config.VENDOR / ".venv"
    python = venv / "bin" / "python"
    if not python.exists():
        _run([sys.executable, "-m", "venv", str(venv)])
        _run([str(python), "-m", "pip", "install", "-q", "--upgrade", "pip"])
        _run([str(python), "-m", "pip", "install", "-q", *config.GENERATOR_DEPS])
    versions = subprocess.run(
        [str(python), "-c",
         "import faker, numpy; print(faker.VERSION); print(numpy.__version__)"],
        check=True, capture_output=True, text=True,
    ).stdout.split()
    return python, {"Faker": versions[0], "numpy": versions[1]}


def generate(python, repo):
    if config.RAW.exists():
        for stale in config.RAW.glob("*.csv"):
            stale.unlink()
    config.RAW.mkdir(parents=True, exist_ok=True)

    started = time.time()
    _run([str(python), "datagen.py",
          "-n", str(config.N_CUSTOMERS),
          "-seed", str(config.SEED),
          "-o", str(config.RAW),
          config.START_DATE, config.END_DATE],
         cwd=repo, stdout=subprocess.DEVNULL)
    return time.time() - started


def main():
    repo = clone_generator()
    python, versions = ensure_venv(repo)
    print(f"generator deps: Faker {versions['Faker']}, numpy {versions['numpy']}")

    elapsed = generate(python, repo)
    files = sorted(p.name for p in config.RAW.glob("*.csv"))
    size = sum((config.RAW / f).stat().st_size for f in files)
    print(f"generated {len(files)} files, {size / 1e6:.0f} MB, in {elapsed:.1f}s")

    config.MANIFEST_PATH.write_text(json.dumps({
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "generator_repo": config.GENERATOR_REPO,
        "generator_commit": config.GENERATOR_COMMIT,
        "generator_licence": "MIT, Copyright (c) 2016-2022 Brandon Harris",
        "generator_deps": versions,
        "python": sys.version.split()[0],
        "seed": config.SEED,
        "n_customers": config.N_CUSTOMERS,
        "start_date": config.START_DATE,
        "end_date": config.END_DATE,
        "csv_files": len(files),
        "csv_bytes": size,
        "generate_seconds": round(elapsed, 1),
    }, indent=2) + "\n")
    print(f"wrote {config.MANIFEST_PATH.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
