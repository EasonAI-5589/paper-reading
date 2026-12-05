#!/usr/bin/env python3
"""Scan arXiv for new papers by watchlist L1/L2 anchors and reconcile with this repo."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ANCHORS_PATH = Path(__file__).resolve().parent / "watchlist_anchors.json"
CACHE_DIR = Path.home() / ".cache" / "paper-reading-radar"
ARXIV_API = "https://export.arxiv.org/api/query"
ATOM_NS = {"a": "http://www.w3.org/2005/Atom"}
SKIP_ROOT_DIRS = {".git", ".github", "docs", "scripts", "zotero", "zotero-export"}
ARXIV_ID_RE = re.compile(r"(?<![0-9])(\d{4}\.\d{4,5})(?:v\d+)?(?![0-9])")


def normalize_text(value: str) -> str:
    """Fold diacritics and collapse whitespace for resilient name/keyword matching."""
    nfkd = unicodedata.normalize("NFKD", value)
    ascii_ish = "".join(ch for ch in nfkd if not unicodedata.combining(ch))
    return " ".join(ascii_ish.lower().split())


def load_anchors() -> dict:
    return json.loads(ANCHORS_PATH.read_text(encoding="utf-8"))


def scan_local_repo() -> tuple[dict[str, dict], dict[str, list[str]]]:
    """Return (arxiv_id -> {status, path}, arxiv_id -> [timeline paths])."""
    collected: dict[str, dict] = {}
    timeline_only: dict[str, list[str]] = {}

    stack = [p for p in ROOT.iterdir() if p.is_dir() and p.name not in SKIP_ROOT_DIRS]
    while stack:
        current = stack.pop()
        if current.name.startswith("["):
            rel_dir = str(current.relative_to(ROOT))
            status = "read" if "\u2705" in current.name else "card"
            ids_found: set[str] = set()

            dir_match = re.search(r"\[Arxiv\s+(\d{4}\.\d{4,5})(?:\s+(?:Oral|Spotlight|TR))?\]", current.name, re.I)
            if dir_match:
                ids_found.add(dir_match.group(1))

            readme = current / "README.md"
            if readme.is_file():
                lines = readme.read_text(encoding="utf-8", errors="ignore").splitlines()
                header_and_bib: list[str] = []
                in_bib = False
                for line in lines:
                    stripped = line.strip()
                    if stripped.startswith("- **") or stripped.startswith("#"):
                        header_and_bib.append(line)
                    elif stripped.startswith("```bibtex"):
                        in_bib = True
                    elif stripped.startswith("```") and in_bib:
                        in_bib = False
                    elif in_bib:
                        header_and_bib.append(line)
                for chunk in header_and_bib:
                    if "arxiv" in chunk.lower():
                        ids_found.update(ARXIV_ID_RE.findall(chunk))

            for aid in ids_found:
                existing = collected.get(aid)
                if existing is None or (existing["status"] == "card" and status == "read"):
                    collected[aid] = {"status": status, "path": rel_dir}
        elif not (current / ".git").exists():
            stack.extend(p for p in current.iterdir() if p.is_dir())

    for tl in sorted((ROOT / "Agent").glob("*/TIMELINE.md")):
        rel_tl = str(tl.relative_to(ROOT))
        text = tl.read_text(encoding="utf-8", errors="ignore")
        for match in re.finditer(r"(?:arxiv\.org/(?:abs|pdf|html)/|arXiv:)(\d{4}\.\d{4,5})", text):
            aid = match.group(1)
            timeline_only.setdefault(aid, [])
            if rel_tl not in timeline_only[aid]:
                timeline_only[aid].append(rel_tl)

    return collected, timeline_only


def resolve_org_ids(config: dict, raw_org: str) -> list[tuple[str, set[str] | None]]:
    """Resolve --org tokens to (org_id, track_ids) pairs; track_ids None means all tracks.

    Tokens and group members may be an org id or "org_id/track_id" (one team inside a lab).
    """
    groups = config.get("groups", {})
    tracks_by_org = {org["id"]: {t["id"] for t in org["tracks"]} for org in config["orgs"]}
    selected: dict[str, set[str] | None] = {}

    def add(member: str) -> None:
        oid, _, tid = member.partition("/")
        if oid not in tracks_by_org or (tid and tid not in tracks_by_org[oid]):
            known = ", ".join(list(groups.keys()) + sorted(tracks_by_org))
            raise SystemExit(f"Unknown --org token '{member}'. Valid options: {known} (or org/track)")
        if not tid:
            selected[oid] = None
        elif oid not in selected:
            selected[oid] = {tid}
        elif selected[oid] is not None:
            selected[oid].add(tid)

    for token in (part.strip().lower() for part in raw_org.split(",") if part.strip()):
        for member in groups.get(token, [token]):
            add(member)
    return list(selected.items())


def fetch_arxiv_xml(
    query: str,
    max_results: int,
    cache_ttl_hours: float,
    use_cache: bool,
    delay_state: dict,
    delay: float,
) -> tuple[bytes | None, bool, str | None]:
    """Fetch Atom XML from cache or arXiv API with rate limiting and retry."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_key = hashlib.sha256(f"{max_results}|{query}".encode("utf-8")).hexdigest()[:24]
    cache_file = CACHE_DIR / f"{cache_key}.xml"

    if use_cache and cache_file.is_file() and cache_ttl_hours > 0:
        age_hours = (time.time() - cache_file.stat().st_mtime) / 3600.0
        if age_hours <= cache_ttl_hours:
            return cache_file.read_bytes(), True, None

    url = (
        f"{ARXIV_API}?search_query={urllib.parse.quote(query)}"
        f"&sortBy=submittedDate&sortOrder=descending&max_results={max_results}"
    )

    last_err: str | None = None
    for attempt in range(3):
        elapsed = time.monotonic() - delay_state["last_net"]
        if delay_state["calls"] > 0 and elapsed < delay:
            time.sleep(delay - elapsed)
        delay_state["last_net"] = time.monotonic()
        delay_state["calls"] += 1

        req = urllib.request.Request(
            url,
            headers={"User-Agent": "paper-reading-radar/1.0 (+https://github.com/EasonAI-5589/paper-reading)"},
        )
        try:
            with urllib.request.urlopen(req, timeout=25) as resp:
                data = resp.read()
            cache_file.write_bytes(data)
            return data, False, None
        except urllib.error.HTTPError as exc:
            last_err = f"HTTP {exc.code}: {exc.reason}"
            if exc.code in (429, 503) and attempt < 2:
                backoff = 6.0 * (2**attempt)
                print(f"[WARN] arXiv returned {exc.code}, sleeping {backoff:.0f}s before retry...", file=sys.stderr)
                time.sleep(backoff)
                continue
            break
        except Exception as exc:  # noqa: BLE001
            last_err = str(exc)
            if attempt < 2:
                time.sleep(4.0)
                continue
            break
    return None, False, last_err


def parse_entries(xml_bytes: bytes) -> list[dict]:
    root = ET.fromstring(xml_bytes)
    results: list[dict] = []
    for entry in root.findall("a:entry", ATOM_NS):
        raw_id = entry.find("a:id", ATOM_NS).text.split("/abs/")[-1].strip()
        m_ver = re.match(r"^(.+?)(v\d+)?$", raw_id)
        base_id = m_ver.group(1) if m_ver else raw_id
        version = m_ver.group(2) or "v1" if m_ver else ""
        published = entry.find("a:published", ATOM_NS).text[:10]
        updated = entry.find("a:updated", ATOM_NS).text[:10]
        title = " ".join(entry.find("a:title", ATOM_NS).text.split())
        authors = [a.find("a:name", ATOM_NS).text.strip() for a in entry.findall("a:author", ATOM_NS)]
        summary = " ".join(entry.find("a:summary", ATOM_NS).text.split())
        comment_el = entry.find("{http://arxiv.org/schemas/atom}comment")
        comment = " ".join(comment_el.text.split()) if comment_el is not None and comment_el.text else ""
        categories = [c.attrib.get("term", "") for c in entry.findall("a:category", ATOM_NS)]
        results.append(
            {
                "base_id": base_id,
                "version": version,
                "raw_id": raw_id,
                "published": published,
                "updated": updated,
                "title": title,
                "authors": authors,
                "summary": summary,
                "comment": comment,
                "categories": [c for c in categories if c],
                "url": f"https://arxiv.org/abs/{base_id}",
            }
        )
    return results


def detect_paper_signals(paper: dict) -> list[str]:
    """Detect deterministic Oral/Spotlight/TR/Code signals from arXiv metadata."""
    comment = paper.get("comment") or ""
    title = paper.get("title") or ""
    summary = paper.get("summary") or ""
    signals: list[str] = []
    if re.search(r"\boral\b", comment, re.I):
        signals.append("Oral")
    if re.search(r"\bspotlight\b", comment, re.I):
        signals.append("Spotlight")
    if re.search(r"\b(?:technical report|model card|system card)\b", f"{title} {comment}", re.I):
        signals.append("TR")
    if re.search(r"(?:github\.com|huggingface\.co)/", f"{comment} {summary}", re.I):
        signals.append("Code")
    return signals


def matches_track_filters(paper: dict, track: dict) -> bool:
    author_match_any = track.get("author_match_any")
    if author_match_any:
        norm_authors = {normalize_text(a) for a in paper["authors"]}
        norm_targets = {normalize_text(t) for t in author_match_any}
        if not (norm_authors & norm_targets):
            return False

    blob = normalize_text(paper["title"] + " " + paper["summary"])
    require_any = track.get("require_any_keywords")
    if require_any:
        if not any(normalize_text(kw) in blob for kw in require_any):
            return False

    exclude_any = track.get("exclude_any_keywords")
    if exclude_any:
        if any(normalize_text(kw) in blob for kw in exclude_any):
            return False

    return True


def repo_status_for(aid: str, collected: dict[str, dict], timeline_only: dict[str, list[str]]) -> tuple[str, str, str]:
    if aid in collected:
        info = collected[aid]
        if info["status"] == "read":
            return "read", "✅ 已精读", info["path"]
        return "card", "📄 卡片", info["path"]
    if aid in timeline_only:
        return "timeline", "🕒 仅时间线", timeline_only[aid][0]
    return "uncollected", "🆕 未收录", ""


def print_orgs(config: dict) -> None:
    print("# Watchlist 配置机构清单（共 %d 家）\n" % len(config["orgs"]))
    print("| ID | 名称 | 分组 | 层级 | arXiv Track 数 | 一线署名说明 |")
    print("|---|---|---|---|---|---|")
    for org in config["orgs"]:
        tracks = ", ".join(t["id"] for t in org["tracks"])
        print(
            f"| `{org['id']}` | {org['name']} | {org['region']} | `{org['tier']}` | "
            f"{len(org['tracks'])} | {tracks} |"
        )
    print("\n可用组合别名：", ", ".join(f"`{k}`" for k in config["groups"]))


def main() -> int:
    parser = argparse.ArgumentParser(description="Scan arXiv via L1+L2 watchlist anchors.")
    parser.add_argument("--org", default="google", help="Org id(s) comma-separated or group alias (default: google)")
    parser.add_argument("--list-orgs", action="store_true", help="List configured orgs/groups and exit")
    parser.add_argument("--days", type=int, default=30, help="Look back N days from today (ignored if --since is set)")
    parser.add_argument("--since", default=None, help="Cutoff YYYY-MM-DD on first published date")
    parser.add_argument("--max-per-track", type=int, default=25, help="Max results fetched per track (default: 25)")
    parser.add_argument("--uncollected-only", action="store_true", help="Show only uncollected or timeline-only papers")
    parser.add_argument("--unread-only", action="store_true", help="Show unread papers (excludes only ✅ read dirs; keeps 📄 cards)")
    parser.add_argument("--with-abstract", action="store_true", help="Include abstract preview under each paper")
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    parser.add_argument("--delay", type=float, default=3.2, help="Min seconds between arXiv API calls (default: 3.2)")
    parser.add_argument("--cache-ttl", type=float, default=6.0, help="Cache TTL in hours (default: 6.0)")
    parser.add_argument("--no-cache", action="store_true", help="Bypass local cache and query live arXiv API")
    args = parser.parse_args()

    config = load_anchors()
    if args.list_orgs:
        print_orgs(config)
        return 0

    since_date = args.since or (dt.date.today() - dt.timedelta(days=args.days)).isoformat()
    org_ids = resolve_org_ids(config, args.org)
    orgs_by_id = {org["id"]: org for org in config["orgs"]}

    collected, timeline_only = scan_local_repo()
    delay_state = {"calls": 0, "last_net": 0.0}

    report: list[dict] = []
    for oid, track_ids in org_ids:
        org = orgs_by_id[oid]
        merged_papers: dict[str, dict] = {}
        track_stats: list[dict] = []

        for track in org["tracks"]:
            if track_ids is not None and track["id"] not in track_ids:
                continue
            xml_bytes, from_cache, err = fetch_arxiv_xml(
                query=track["query"],
                max_results=args.max_per_track,
                cache_ttl_hours=args.cache_ttl,
                use_cache=not args.no_cache,
                delay_state=delay_state,
                delay=args.delay,
            )
            if xml_bytes is None:
                track_stats.append(
                    {"track_id": track["id"], "label": track["label"], "error": err, "raw": 0, "kept": 0}
                )
                print(f"[WARN] {org['id']}/{track['id']} failed: {err}", file=sys.stderr)
                continue

            entries = parse_entries(xml_bytes)
            kept = 0
            for paper in entries:
                if paper["published"] < since_date:
                    continue
                if not matches_track_filters(paper, track):
                    continue
                kept += 1
                aid = paper["base_id"]
                code, badge, loc = repo_status_for(aid, collected, timeline_only)
                if aid not in merged_papers:
                    paper["repo_state"] = code
                    paper["repo_badge"] = badge
                    paper["repo_path"] = loc
                    paper["signals"] = detect_paper_signals(paper)
                    paper["matched_tracks"] = [track["label"]]
                    paper["matched_track_ids"] = [track["id"]]
                    merged_papers[aid] = paper
                else:
                    if track["label"] not in merged_papers[aid]["matched_tracks"]:
                        merged_papers[aid]["matched_tracks"].append(track["label"])
                        merged_papers[aid]["matched_track_ids"].append(track["id"])

            track_stats.append(
                {
                    "track_id": track["id"],
                    "label": track["label"],
                    "cached": from_cache,
                    "raw": len(entries),
                    "kept": kept,
                    "error": None,
                }
            )

        items = sorted(merged_papers.values(), key=lambda x: (x["published"], x["base_id"]), reverse=True)
        if args.uncollected_only:
            items = [p for p in items if p["repo_state"] in ("uncollected", "timeline")]
        elif args.unread_only:
            items = [p for p in items if p["repo_state"] != "read"]

        report.append(
            {
                "org_id": org["id"],
                "name": org["name"],
                "region": org["region"],
                "tier": org["tier"],
                "l1_leaders": org["l1_leaders"],
                "non_arxiv_channels": org.get("non_arxiv_channels", []),
                "track_stats": track_stats,
                "papers": items,
            }
        )

    if args.json:
        print(
            json.dumps(
                {
                    "since": since_date,
                    "orgs": report,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    print(f"# arXiv L1+L2 雷达报告（since `{since_date}`，本地库对账：{len(collected)} 篇已建档 + {len(timeline_only)} 篇时间线）\n")
    for block in report:
        print(f"## {block['name']} [`{block['org_id']}` · `{block['tier']}`]")
        print(f"- **L1 掌门 / 核心负责人**: {', '.join(block['l1_leaders'])}")
        if block["non_arxiv_channels"]:
            ch = " · ".join(f"[{c['name']}]({c['url']})" for c in block["non_arxiv_channels"])
            print(f"- **非 arXiv 一手通道**: {ch}")
        stat_str = " | ".join(
            f"`{s['track_id']}`: {s['kept']}/{s['raw']}" + (" [ERR]" if s.get("error") else (" (cache)" if s.get("cached") else ""))
            for s in block["track_stats"]
        )
        print(f"- **Track 命中**: {stat_str}")

        papers = block["papers"]
        counts = {
            k: sum(1 for p in papers if p["repo_state"] == k)
            for k in ("read", "card", "timeline", "uncollected")
        }
        print(
            f"- **去重后共 {len(papers)} 篇**: "
            f"✅ 已精读 {counts['read']} · 📄 卡片 {counts['card']} · 🕒 仅时间线 {counts['timeline']} · 🆕 未收录 {counts['uncollected']}\n"
        )

        if not papers:
            print("*(当前窗口内无匹配记录)*\n")
            continue

        print("| 发布 | arXiv | 仓库状态 | L2 线 | 标题与核心作者 |")
        print("|---|---|---|---|---|")
        for p in papers:
            auths = p["authors"]
            auth_str = ", ".join(auths[:4]) + (f" ... (+{len(auths) - 6}) " + ", ".join(auths[-2:]) if len(auths) > 6 else (", " + ", ".join(auths[4:]) if len(auths) > 4 else ""))
            tracks_short = " / ".join(p["matched_track_ids"])
            loc_note = f" (`{p['repo_path']}`)" if p["repo_path"] else ""
            sigs = p.get("signals") or []
            sig_badges = (" " + " ".join(f"`{s}`" for s in sigs)) if sigs else ""
            print(
                f"| {p['published']} | [{p['raw_id']}]({p['url']}) | {p['repo_badge']}{loc_note} | "
                f"`{tracks_short}` | **{p['title']}**{sig_badges}<br/>_{auth_str}_ |"
            )
            if args.with_abstract:
                print(f"| | | | 摘要 | {p['summary'][:220]}... |")
        print()

    return 0


if __name__ == "__main__":
    sys.exit(main())
