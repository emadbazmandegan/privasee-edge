#!/usr/bin/env python3
"""
Privasee launcher.

This is a thin wrapper around orchestration/pipeline/main.py with optional
named profiles for common run configurations.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
from dataclasses import dataclass
from pathlib import Path

APPS_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = APPS_ROOT.parent
ORCHESTRATION_MAIN = PROJECT_ROOT / "orchestration" / "pipeline" / "main.py"
RUNTIME_MAIN = APPS_ROOT / "runtime" / "main.py"
PROFILE_DIR = APPS_ROOT / "profiles"
DEFAULT_PYTHON = Path(sys.executable)


@dataclass(frozen=True)
class Profile:
    name: str
    description: str
    args: list[str]


def _expand_token(raw: str) -> str:
    return (
        raw.replace("${PROJECT_ROOT}", str(PROJECT_ROOT))
        .replace("${APPS_ROOT}", str(APPS_ROOT))
        .replace("${HOME}", str(Path.home()))
    )


def _normalize_remainder(values: list[str]) -> list[str]:
    if values and values[0] == "--":
        return values[1:]
    return values


def _extract_dry_run(values: list[str], inherited_dry_run: bool) -> tuple[list[str], bool]:
    dry_run = inherited_dry_run
    filtered: list[str] = []
    for value in values:
        if value == "--dry-run":
            dry_run = True
            continue
        filtered.append(value)
    return filtered, dry_run


def _load_profiles() -> dict[str, Profile]:
    profiles: dict[str, Profile] = {}
    if not PROFILE_DIR.exists():
        return profiles
    for path in sorted(PROFILE_DIR.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Invalid profile format: {path}")
        description = str(data.get("description", "")).strip() or "(no description)"
        raw_args = data.get("args", [])
        if not isinstance(raw_args, list) or any(not isinstance(x, str) for x in raw_args):
            raise ValueError(f"Profile args must be a list[str]: {path}")
        profiles[path.stem] = Profile(
            name=path.stem,
            description=description,
            args=[_expand_token(x) for x in raw_args],
        )
    return profiles


def _build_cmd(python_bin: Path, pipeline_args: list[str]) -> list[str]:
    return [str(python_bin), str(ORCHESTRATION_MAIN), *pipeline_args]


def _print_cmd(cmd: list[str]) -> None:
    print(" ".join(shlex.quote(part) for part in cmd))


def _run_cmd(cmd: list[str], dry_run: bool) -> int:
    if dry_run:
        _print_cmd(cmd)
        return 0
    # Replace launcher process with target process so signals/shutdown propagate cleanly.
    try:
        os.execv(cmd[0], cmd)
    except OSError as exc:
        print(f"Failed to exec command: {exc}", file=sys.stderr)
        return 1
    return 0


def _resolve_python(path: Path) -> Path:
    resolved = path.expanduser()
    if not resolved.is_absolute():
        resolved = PROJECT_ROOT / resolved
    return resolved


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Privasee app launcher")
    parser.add_argument("--dry-run", action="store_true", help="print command and exit")
    parser.add_argument(
        "--python",
        type=Path,
        default=Path(os.environ.get("PRIVASEE_PYTHON", str(DEFAULT_PYTHON))),
        help="Python interpreter to run orchestration with",
    )

    subparsers = parser.add_subparsers(dest="subcommand", required=True)

    subparsers.add_parser("demo", help="run one offline sample with simulated inputs")
    subparsers.add_parser("list", help="list available launch profiles")

    show_parser = subparsers.add_parser("show", help="show expanded command for a profile")
    show_parser.add_argument("name", type=str, help="profile name")

    run_parser = subparsers.add_parser("run", help="run pipeline with explicit args")
    run_parser.add_argument(
        "--dry-run", dest="run_dry_run", action="store_true", help="print command and exit"
    )
    run_parser.add_argument(
        "pipeline_args",
        nargs=argparse.REMAINDER,
        help="arguments passed to orchestration (prefix with -- if needed)",
    )

    profile_parser = subparsers.add_parser("profile", help="run a named profile")
    profile_parser.add_argument("name", type=str, help="profile name")
    profile_parser.add_argument(
        "pipeline_args",
        nargs=argparse.REMAINDER,
        help="extra orchestration args appended after profile args",
    )

    ui_parser = subparsers.add_parser("ui", help="run the local web UI wrapper")
    ui_parser.add_argument(
        "--dry-run", dest="ui_dry_run", action="store_true", help="print command and exit"
    )
    ui_parser.add_argument(
        "app_args",
        nargs=argparse.REMAINDER,
        help="arguments passed to apps/runtime/main.py ui",
    )

    headless_parser = subparsers.add_parser("headless", help="run the headless wrapper")
    headless_parser.add_argument(
        "--dry-run",
        dest="headless_dry_run",
        action="store_true",
        help="print command and exit",
    )
    headless_parser.add_argument(
        "app_args",
        nargs=argparse.REMAINDER,
        help="arguments passed to apps/runtime/main.py headless",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not ORCHESTRATION_MAIN.exists():
        print(f"Orchestration entrypoint not found: {ORCHESTRATION_MAIN}", file=sys.stderr)
        return 1
    if not RUNTIME_MAIN.exists():
        print(f"App runtime entrypoint not found: {RUNTIME_MAIN}", file=sys.stderr)
        return 1

    try:
        profiles = _load_profiles()
    except Exception as exc:
        print(f"Failed to read profiles: {exc}", file=sys.stderr)
        return 1

    python_bin = _resolve_python(args.python)
    if not python_bin.exists():
        print(f"Python interpreter not found: {python_bin}", file=sys.stderr)
        return 1

    if args.subcommand == "list":
        if not profiles:
            print("No profiles found.")
            return 0
        print("Available profiles:")
        for profile_name in sorted(profiles):
            profile = profiles[profile_name]
            print(f"  {profile.name:<24} {profile.description}")
        return 0

    if args.subcommand == "show":
        profile = profiles.get(args.name)
        if profile is None:
            print(f"Unknown profile: {args.name}", file=sys.stderr)
            return 1
        _print_cmd(_build_cmd(python_bin, profile.args))
        return 0

    if args.subcommand == "run":
        pipeline_args = _normalize_remainder(args.pipeline_args)
        pipeline_args, dry_run = _extract_dry_run(
            pipeline_args,
            inherited_dry_run=bool(args.dry_run or args.run_dry_run),
        )
        cmd = _build_cmd(python_bin, pipeline_args)
        return _run_cmd(cmd, dry_run=dry_run)

    if args.subcommand == "profile":
        profile = profiles.get(args.name)
        if profile is None:
            print(f"Unknown profile: {args.name}", file=sys.stderr)
            return 1
        extra_args = _normalize_remainder(args.pipeline_args)
        extra_args, dry_run = _extract_dry_run(extra_args, inherited_dry_run=bool(args.dry_run))
        cmd = _build_cmd(python_bin, [*profile.args, *extra_args])
        return _run_cmd(cmd, dry_run=dry_run)

    if args.subcommand == "demo":
        return _run_cmd(
            [
                str(python_bin),
                str(RUNTIME_MAIN),
                "headless",
                "--runtime-mode",
                "simulate",
                "--image-source",
                "demo",
                "--once",
            ],
            dry_run=args.dry_run,
        )

    if args.subcommand == "ui":
        app_args = _normalize_remainder(args.app_args)
        app_args, dry_run = _extract_dry_run(
            app_args, inherited_dry_run=bool(args.dry_run or args.ui_dry_run)
        )
        cmd = [str(python_bin), str(RUNTIME_MAIN), "ui", "--image-source", "demo", *app_args]
        return _run_cmd(cmd, dry_run=dry_run)

    if args.subcommand == "headless":
        app_args = _normalize_remainder(args.app_args)
        app_args, dry_run = _extract_dry_run(
            app_args,
            inherited_dry_run=bool(args.dry_run or args.headless_dry_run),
        )
        cmd = [str(python_bin), str(RUNTIME_MAIN), "headless", *app_args]
        return _run_cmd(cmd, dry_run=dry_run)

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
