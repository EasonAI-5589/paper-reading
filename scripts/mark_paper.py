#!/usr/bin/env python3
"""Toggle status/importance suffix badges, org tags, and bracket tier tags on paper directories.

Naming convention:
  `[<Venue/Arxiv> <Year/ID> [Oral|Spotlight|TR]] <ShortName> (<Org>) ✅⭐`
using single codepoints U+2705 (✅) and U+2B50 (⭐) without variation selectors.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit, urlunsplit

from check_repository import EXPORT_DIR, ROOT, is_deep_read, tracked_files
from repo_status import paper_dirs

READ_BADGE = "\u2705"
STAR_BADGE = "\u2b50"
TIER_CHOICES = ("Oral", "Spotlight", "TR")
TIER_CANONICAL = {t.lower(): t for t in TIER_CHOICES}
REWRITE_PATTERN = re.compile(r"(!?\[(?:[^\[\]]|\[[^\]]*\])*\])\(([^)]+)\)")


def parse_badges(name: str) -> tuple[str, bool, bool]:
    """Return `(base_name, has_read_badge, has_star_badge)` for a directory name."""
    cleaned = name.replace("\ufe0f", "")
    match = re.search(r"([\s\u2705\u2b50]+)$", cleaned)
    tail = match.group(1) if match else ""
    base = cleaned[: match.start()] if match else cleaned
    return base, READ_BADGE in tail, STAR_BADGE in tail


def format_dir_name(base: str, read: bool, star: bool) -> str:
    """Build canonical directory name with ` ✅`, ` ⭐`, or ` ✅⭐` suffix."""
    badges = (READ_BADGE if read else "") + (STAR_BADGE if star else "")
    return f"{base} {badges}" if badges else base


def split_org(base: str) -> tuple[str, str | None]:
    """Split trailing ` (<org>)` tag from a directory base name without badges."""
    match = re.search(r"\s+\(([^()]+)\)$", base)
    if not match:
        return base, None
    return base[: match.start()], match.group(1).strip()


def format_dir_name_with_org(stem: str, org: str | None, read: bool, star: bool) -> str:
    """Build canonical directory name with optional ` (<org>)` and ` ✅` / ` ⭐` / ` ✅⭐` suffix."""
    clean_org = org.replace("\ufe0f", "").strip() if org else None
    base = f"{stem} ({clean_org})" if clean_org else stem
    return format_dir_name(base, read, star)


def split_bracket_tier(stem: str) -> tuple[str, str | None, str]:
    """Split leading `[<prefix> [Oral|Spotlight|TR]] <rest>` into `(prefix, tier, rest)`."""
    match = re.match(r"^\[([^\]]+)\](.*)$", stem)
    if not match:
        raise ValueError(f"stem does not start with bracketed tag: {stem}")
    bracket_raw = match.group(1).strip()
    rest = match.group(2)
    tier_match = re.search(r"\s+(Oral|Spotlight|TR)$", bracket_raw, re.I)
    if not tier_match:
        return bracket_raw, None, rest
    tier = TIER_CANONICAL[tier_match.group(1).lower()]
    return bracket_raw[: tier_match.start()].strip(), tier, rest


def format_stem_with_tier(bracket_base: str, tier: str | None, rest: str) -> str:
    """Rebuild `[<bracket_base> [tier]]<rest>` from split components."""
    bracket = f"{bracket_base} {tier}" if tier else bracket_base
    return f"[{bracket}]{rest}"


def dirty_paper_dirs() -> set[Path]:
    """Return resolved paper directories containing uncommitted or untracked changes."""
    result = subprocess.run(
        ["git", "status", "--porcelain=v1", "-z"],
        cwd=ROOT,
        check=True,
        capture_output=True,
    )
    dirty: set[Path] = set()
    entries = [item for item in result.stdout.split(b"\0") if item]
    idx = 0
    while idx < len(entries):
        entry = entries[idx].decode()
        status = entry[:2]
        paths_to_check = [ROOT / entry[3:]]
        if status[0] in ("R", "C") and idx + 1 < len(entries):
            idx += 1
            paths_to_check.append(ROOT / entries[idx].decode())
        for path in paths_to_check:
            resolved = path.resolve()
            for candidate in (resolved, *resolved.parents):
                if ROOT in candidate.parents and candidate.name.startswith("["):
                    dirty.add(candidate)
        idx += 1
    return dirty


def resolve_input_dir(raw_path: str) -> Path:
    """Resolve user-provided paper directory path inside ROOT and validate it."""
    candidate = Path(raw_path)
    resolved = candidate.resolve() if candidate.exists() else (ROOT / candidate).resolve()
    if ROOT not in resolved.parents or not resolved.is_dir():
        raise ValueError(f"not a paper directory inside repository: {raw_path}")
    base, _, _ = parse_badges(resolved.name)
    if not base.startswith("["):
        raise ValueError(f"directory name does not start with '[': {resolved.relative_to(ROOT)}")
    return resolved


def rewrite_links(renames: dict[Path, Path]) -> int:
    """Update Markdown links across tracked files (excluding zotero-export/)."""
    updated_files = 0
    for markdown in tracked_files():
        rel = markdown.relative_to(ROOT)
        if not markdown.is_file() or markdown.suffix.lower() != ".md" or rel.parts[0] == EXPORT_DIR:
            continue

        original = markdown.read_text(encoding="utf-8")
        md_dir = markdown.parent.resolve()
        in_fence = False
        changed = False
        new_lines: list[str] = []

        def replace_match(match: re.Match[str]) -> str:
            nonlocal changed
            label_part = match.group(1)
            raw_target = match.group(2)
            stripped = raw_target.strip().strip("<>")
            parts = stripped.split(maxsplit=1)
            if not parts:
                return match.group(0)
            target = parts[0]
            title_suffix = f" {parts[1]}" if len(parts) > 1 and "<" not in raw_target else ""
            if "xxx." in target or target == "...":
                return match.group(0)
            parsed = urlsplit(target)
            if parsed.scheme or parsed.netloc or target.startswith(("#", "mailto:")):
                return match.group(0)
            unquoted_path = unquote(parsed.path)
            if not unquoted_path:
                return match.group(0)

            resolved = Path(os.path.normpath(md_dir / unquoted_path))
            for candidate in (resolved, *resolved.parents):
                if candidate in renames:
                    old_dir = candidate
                    new_dir = renames[old_dir]
                    new_resolved = new_dir if resolved == old_dir else new_dir / resolved.relative_to(old_dir)
                    rel_posix = Path(os.path.relpath(new_resolved, md_dir)).as_posix()
                    if unquoted_path.startswith("./") and not rel_posix.startswith((".", "/")):
                        rel_posix = "./" + rel_posix
                    if unquoted_path.endswith("/") and not rel_posix.endswith("/"):
                        rel_posix += "/"
                    encoded_path = quote(rel_posix, safe="/.-_~")
                    new_url = urlunsplit(("", "", encoded_path, parsed.query, parsed.fragment))
                    if old_dir.name in label_part:
                        label_part = label_part.replace(old_dir.name, new_dir.name)
                    changed = True
                    return f"{label_part}({new_url}{title_suffix})"
            return match.group(0)

        for line in original.splitlines(keepends=True):
            if line.lstrip().startswith(("```", "~~~")):
                in_fence = not in_fence
                new_lines.append(line)
                continue
            if in_fence:
                new_lines.append(line)
                continue
            new_lines.append(REWRITE_PATTERN.sub(replace_match, line))

        if changed:
            markdown.write_text("".join(new_lines), encoding="utf-8")
            updated_files += 1

    return updated_files


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Manage ✅ / ⭐ suffixes on paper-reading directories.")
    parser.add_argument("paths", nargs="*", help="Paper directory path(s) to update.")
    read_group = parser.add_mutually_exclusive_group()
    read_group.add_argument("--read", dest="read", action="store_const", const=True, help="Add ✅ suffix.")
    read_group.add_argument("--unread", dest="read", action="store_const", const=False, help="Remove ✅ suffix.")
    star_group = parser.add_mutually_exclusive_group()
    star_group.add_argument("--star", dest="star", action="store_const", const=True, help="Add ⭐ suffix.")
    star_group.add_argument("--unstar", dest="star", action="store_const", const=False, help="Remove ⭐ suffix.")
    org_group = parser.add_mutually_exclusive_group()
    org_group.add_argument("--org", metavar="ORG", help="Set or replace trailing (<ORG>) institution tag.")
    org_group.add_argument("--clear-org", action="store_true", help="Remove trailing (<ORG>) institution tag.")
    tier_group = parser.add_mutually_exclusive_group()
    tier_group.add_argument(
        "--tier",
        choices=TIER_CHOICES,
        help="Add or replace bracket tag inside leading [...] (Oral, Spotlight, or TR).",
    )
    tier_group.add_argument("--clear-tier", action="store_true", help="Remove Oral/Spotlight/TR tag from leading [...].")
    parser.add_argument(
        "--sync-read",
        action="store_true",
        help="Sync ✅ suffix across all paper directories based on deep-reading artifacts.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Show planned renames without modifying files.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.sync_read:
        if (
            args.paths
            or args.read is not None
            or args.org is not None
            or args.clear_org
            or args.tier is not None
            or args.clear_tier
        ):
            parser.error(
                "--sync-read cannot be combined with explicit paths, --read/--unread, --org/--clear-org, or --tier/--clear-tier"
            )
        targets = [p.resolve() for p in paper_dirs()]
    else:
        if (
            not args.paths
            or (
                args.read is None
                and args.star is None
                and args.org is None
                and not args.clear_org
                and args.tier is None
                and not args.clear_tier
            )
        ):
            parser.error(
                "provide paper path(s) with --read/--unread/--star/--unstar/--org/--clear-org/--tier/--clear-tier, or pass --sync-read"
            )
        try:
            targets = [resolve_input_dir(p) for p in args.paths]
        except ValueError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2

    dirty = dirty_paper_dirs() if args.sync_read else set()
    renames: dict[Path, Path] = {}
    for old_dir in targets:
        if args.sync_read and old_dir in dirty:
            print(f"SKIP (uncommitted changes): {old_dir.relative_to(ROOT)}")
            continue
        base, has_read, has_star = parse_badges(old_dir.name)
        stem, cur_org = split_org(base)
        bracket_base, cur_tier, title_rest = split_bracket_tier(stem)
        if args.clear_org:
            target_org = None
        elif args.org is not None:
            target_org = args.org.strip() or None
        else:
            target_org = cur_org
        if args.clear_tier:
            target_tier = None
        elif args.tier is not None:
            target_tier = args.tier
        else:
            target_tier = cur_tier
        target_stem = format_stem_with_tier(bracket_base, target_tier, title_rest)
        target_read = is_deep_read(old_dir) if args.sync_read else (has_read if args.read is None else args.read)
        target_star = has_star if args.star is None else args.star
        new_name = format_dir_name_with_org(target_stem, target_org, target_read, target_star)
        if new_name != old_dir.name:
            new_dir = old_dir.parent / new_name
            if new_dir.exists() and new_dir.resolve() != old_dir:
                print(f"ERROR: destination already exists: {new_dir.relative_to(ROOT)}", file=sys.stderr)
                return 2
            renames[old_dir] = new_dir

    if not renames:
        print("No directory renames needed.")
        return 0

    for old_dir, new_dir in sorted(renames.items()):
        print(f"{old_dir.relative_to(ROOT)} -> {new_dir.relative_to(ROOT)}")

    if args.dry_run:
        return 0

    for old_dir, new_dir in sorted(renames.items()):
        subprocess.run(
            ["git", "mv", str(old_dir.relative_to(ROOT)), str(new_dir.relative_to(ROOT))],
            cwd=ROOT,
            check=True,
        )

    updated_files = rewrite_links(renames)
    print(f"Renamed {len(renames)} directory(ies); updated links in {updated_files} Markdown file(s).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
