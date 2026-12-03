#!/usr/bin/env python3
"""Validate the paper-reading repository without third-party dependencies."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parent.parent
# Link text may hold one level of brackets, e.g. [Topic/[CVPR 2025] Name](path).
LINK_PATTERN = re.compile(r"!?\[(?:[^\[\]]|\[[^\]]*\])*\]\(([^)]+)\)")
LARGE_FILE_BYTES = 25 * 1024 * 1024
# This repository is public. Only these Zotero collections may be mirrored into
# zotero-export/; anything else (e.g. submission material) must stay out.
EXPORT_DIR = "zotero-export"
PUBLIC_EXPORT_COLLECTIONS = {
    "AI-Finance",
    "Agent-Memory",
    "Latent-Memory",
    "MLLM-Token-Compression",
    "Medical-AI",
    "Parametric-Memory",
    "RLHF",
    "VLA-RTC",
    "VLA-WM",
    "Video-Chaptering",
}


def tracked_files() -> list[Path]:
    result = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=ROOT,
        check=True,
        capture_output=True,
    )
    return [ROOT / item.decode() for item in result.stdout.split(b"\0") if item]


def local_target(source: Path, raw_target: str) -> Path | None:
    target = raw_target.strip().strip("<>").split(maxsplit=1)[0]
    if "xxx." in target or target == "...":
        return None
    parsed = urlsplit(target)
    if parsed.scheme or parsed.netloc or target.startswith(("#", "mailto:")):
        return None
    path = unquote(parsed.path)
    if not path:
        return None
    return (source.parent / path).resolve()


def is_deep_read(paper_dir: Path) -> bool:
    """Return True when a paper directory has completed deep reading."""
    sections = paper_dir / "sections"
    if sections.is_dir() and any(sections.glob("*.md")):
        return True
    annotated = paper_dir / "images" / "annotated"
    if annotated.is_dir() and any(f.is_file() for f in annotated.iterdir()):
        return True
    images = paper_dir / "images"
    readme = paper_dir / "README.md"
    if images.is_dir() and any(f.is_file() for f in images.iterdir()) and readme.is_file():
        if len(readme.read_text(encoding="utf-8").splitlines()) >= 60:
            return True
    return False


def main() -> int:
    files = tracked_files()
    errors: list[str] = []
    warnings: list[str] = []

    for markdown in (path for path in files if path.suffix.lower() == ".md"):
        try:
            content = markdown.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            errors.append(f"non-UTF-8 Markdown: {markdown.relative_to(ROOT)}")
            continue

        in_fence = False
        for line_number, line in enumerate(content.splitlines(), start=1):
            if line.lstrip().startswith(("```", "~~~")):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            for match in LINK_PATTERN.finditer(line):
                target = local_target(markdown, match.group(1))
                if target is not None and not target.exists():
                    issue = (
                        f"broken link: {markdown.relative_to(ROOT)}:{line_number} "
                        f"-> {match.group(1)}"
                    )
                    generated = markdown.relative_to(ROOT).parts[0] == EXPORT_DIR
                    if match.group(0).startswith("!") or generated:
                        warnings.append(issue)
                    else:
                        errors.append(issue)

    exported = {
        path.relative_to(ROOT).parts[1]
        for path in files
        if path.relative_to(ROOT).parts[0] == EXPORT_DIR and len(path.relative_to(ROOT).parts) > 2
    }
    for name in sorted(exported - PUBLIC_EXPORT_COLLECTIONS):
        errors.append(
            f"collection not cleared for this public repository: {EXPORT_DIR}/{name} "
            "(export with --collection; add it to PUBLIC_EXPORT_COLLECTIONS only if it may be public)"
        )

    section_parents = {
        path.parent.parent
        for path in files
        if path.parent.name == "sections" and path.suffix.lower() == ".md"
    }
    for paper_dir in sorted(section_parents):
        if not (paper_dir / "README.md").is_file():
            errors.append(f"missing README.md: {paper_dir.relative_to(ROOT)}")

    non_paper_roots = {".git", ".github", "docs", "scripts", "zotero", EXPORT_DIR}
    tracked_paper_dirs: set[Path] = set()
    for path in files:
        if "\ufe0f" in path.as_posix():
            errors.append(f"variation selector U+FE0F in path: {path.relative_to(ROOT)}")
        if path.relative_to(ROOT).parts[0] not in non_paper_roots:
            for ancestor in path.parents:
                if ROOT in ancestor.parents and ancestor.name.startswith("["):
                    tracked_paper_dirs.add(ancestor)
        if path.is_file() and path.stat().st_size > LARGE_FILE_BYTES:
            size_mib = path.stat().st_size / (1024 * 1024)
            warnings.append(f"large tracked file ({size_mib:.1f} MiB): {path.relative_to(ROOT)}")

    for paper_dir in sorted(tracked_paper_dirs):
        if is_deep_read(paper_dir) and "\u2705" not in paper_dir.name:
            warnings.append(
                f"deep-read directory missing ✅ suffix: {paper_dir.relative_to(ROOT)} "
                "(run scripts/mark_paper.py --sync-read)"
            )
        elif "\u2705" in paper_dir.name and not is_deep_read(paper_dir):
            warnings.append(f"directory has ✅ suffix without deep-reading artifacts: {paper_dir.relative_to(ROOT)}")

    for warning in warnings:
        print(f"WARN: {warning}")
    for error in errors:
        print(f"ERROR: {error}")

    print(
        f"Checked {sum(path.suffix.lower() == '.md' for path in files)} Markdown files "
        f"and {len(files)} tracked files: {len(errors)} error(s), "
        f"{len(warnings)} warning(s)."
    )
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
