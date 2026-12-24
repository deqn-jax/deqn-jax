"""Locate repository recipes and experiment arms; also callable from shell scripts."""

from pathlib import Path


def config_path(arm: str, configs_dir: str | Path = "configs") -> Path:
    """Find an arm by bare name (or YAML filename), preferring a top-level recipe.

    ``configs_dir`` is explicit so callers comparing worktrees never read the
    invoking tree's recipes. Explicit paths are not rewritten by this helper.
    """
    if not arm or Path(arm).name != arm or arm in {".", ".."}:
        raise ValueError(f"Expected a config arm name, got {arm!r}")
    filename = arm if arm.endswith(".yaml") else f"{arm}.yaml"
    root = Path(configs_dir)
    candidates = (root / filename, root / "experiments" / filename)
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"Config arm {arm!r} not found: {candidates[0]} or {candidates[1]}"
    )


def main() -> None:
    """Print the resolved path without loading a model or training."""
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "arm", help="Recipe or experiment arm name (without directories)"
    )
    parser.add_argument("--configs-dir", type=Path, default=Path("configs"))
    args = parser.parse_args()
    try:
        print(config_path(args.arm, args.configs_dir))
    except (ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
