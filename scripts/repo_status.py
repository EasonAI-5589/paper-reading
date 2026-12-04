#!/usr/bin/env python3
"""Print where the paper-reading repository stands: tree, reading depth, index gaps.

Run it when Eason asks how the repository is doing, then explain the output.
Standard library only; nothing is written.
"""

from __future__ import annotations

import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from check_repository import LINK_PATTERN, ROOT, is_deep_read, local_target

SKIP = {".git", ".github", "docs", "scripts", "zotero", "zotero-export"}
LOOSE = "（根目录散放）"


def paper_dirs() -> list[Path]:
    """A paper directory is any directory named like `[CVPR 2025] VisionZip`."""
    found: list[Path] = []
    stack = [p for p in ROOT.iterdir() if p.is_dir() and p.name not in SKIP]
    while stack:
        path = stack.pop()
        if path.name.startswith("["):
            found.append(path)
        elif not (path / ".git").exists():  # skip submodules
            stack.extend(p for p in path.iterdir() if p.is_dir())
    return sorted(found)


def linked_from(readme: Path) -> set[Path]:
    if not readme.is_file():
        return set()
    targets = (local_target(readme, m.group(1)) for m in LINK_PATTERN.finditer(readme.read_text(encoding="utf-8")))
    return {t for t in targets if t is not None}


def main() -> int:
    papers = paper_dirs()
    by_topic: dict[str, list[Path]] = defaultdict(list)
    for paper in papers:
        parent = paper.parent.relative_to(ROOT)
        by_topic[LOOSE if parent == Path(".") else str(parent)].append(paper)

    home_links = linked_from(ROOT / "README.md")
    read = cards = 0
    unlisted: list[Path] = []
    rows = []
    for topic in sorted(by_topic):
        items = by_topic[topic]
        deep = [p for p in items if is_deep_read(p)]
        boxed = [p for p in items if any((p / "images" / "annotated").glob("*"))]
        read += len(deep)
        cards += len(items) - len(deep)
        # A paper counts as indexed if the home README or a README above it links to it.
        for paper in items:
            readmes = [ancestor / "README.md" for ancestor in paper.parents if ROOT in ancestor.parents]
            if paper not in home_links and not any(paper in linked_from(r) for r in readmes):
                unlisted.append(paper)
        topic_readme = "—" if topic == LOOSE else ("有" if (ROOT / topic / "README.md").is_file() else "无")
        rows.append((topic, len(items), len(deep), len(items) - len(deep), len(boxed), topic_readme))

    starred = sum("\u2b50" in p.name for p in papers)
    tiers = defaultdict(int)
    for p in papers:
        m = re.match(r"^\[([^\]]+)\]", p.name)
        if m:
            t = re.search(r"\b(Oral|Spotlight|TR)\b$", m.group(1).strip(), re.I)
            if t:
                canonical = {"oral": "Oral", "spotlight": "Spotlight", "tr": "TR"}[t.group(1).lower()]
                tiers[canonical] += 1
    print(f"# paper-reading 现状\n")
    print(
        f"共 {len(papers)} 个论文目录：已完成精读 {read}（✅），仅卡片 {cards}，重点标星 {starred}（⭐）；"
        f"级别标注 Oral {tiers['Oral']} · Spotlight {tiers['Spotlight']} · TR {tiers['TR']}。\n"
    )
    print("| 课题目录 | 论文 | 精读 | 仅卡片 | 红框图 | 课题 README |")
    print("|---|---|---|---|---|---|")
    for row in rows:
        print("| " + " | ".join(str(cell) for cell in row) + " |")

    empty = sorted(
        str(p.relative_to(ROOT))
        for p in ROOT.iterdir()
        if p.is_dir() and p.name not in SKIP and not p.name.startswith("[") and not any(p.iterdir())
    )
    if empty:
        print("\n空课题目录：" + "、".join(empty))

    print(f"\n## 索引没列到的论文（{len(unlisted)}）\n")
    for paper in unlisted:
        print(f"- {paper.relative_to(ROOT)}")

    lessons = (ROOT / "LESSONS.md").read_text(encoding="utf-8")
    figures = (ROOT / "FIGURES.md").read_text(encoding="utf-8")
    print("\n## 账本\n")
    print("- LESSONS.md 待回流：%d 条" % lessons.count("| 待回流 |"))
    print("- FIGURES.md 候选图：%d 张" % figures.count("| 候选 |"))

    check = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "check_repository.py")], capture_output=True, text=True
    )
    print("\n## 检查脚本\n")
    print(check.stdout.strip().splitlines()[-1])
    kinds: dict[str, int] = defaultdict(int)
    for line in check.stdout.splitlines():
        if line.startswith(("WARN: ", "ERROR: ")):
            kinds[line.split(":", 2)[0] + ": " + line.split(": ", 1)[1].split(":")[0].split(" (")[0]] += 1
    for kind, count in sorted(kinds.items()):
        print(f"- {kind} × {count}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
