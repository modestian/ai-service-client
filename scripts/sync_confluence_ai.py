#!/usr/bin/env python3
"""Mirror the Sichuan University AI Confluence section to local Markdown."""

from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import os
import posixpath
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from html.parser import HTMLParser
from http.cookiejar import CookieJar
from pathlib import Path, PurePosixPath
from typing import Callable, Iterable


BASE_URL = "https://wiki.suncaper.net"
SPACE_KEY = "scu2023"
AI_PAGE_ID = "183666238"
DEFAULT_OUTPUT = Path("docs/wiki/scu2023/artificial-intelligence")
USER_AGENT = "Codex Confluence Mirror/1.0"


def now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()


def safe_segment(value: str, fallback: str = "untitled") -> str:
    value = html.unescape(value or "").strip()
    value = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", value)
    value = re.sub(r"\s+", " ", value).strip(" .")
    return value[:100] or fallback


def ensure_suffix(segment: str, page_id: str) -> str:
    suffix = f"--{page_id}"
    if segment.endswith(suffix):
        return segment
    return f"{segment}{suffix}"


def text_from_html(value: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", value or ""))).strip()


def json_loads_bytes(data: bytes) -> dict:
    return json.loads(data.decode("utf-8-sig"))


class ConfluenceClient:
    def __init__(self, base_url: str, username: str, password: str):
        self.base_url = base_url.rstrip("/")
        self.username = username
        self.password = password
        self.cookies = CookieJar()
        self.opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(self.cookies))

    def request(self, path_or_url: str, *, data: bytes | None = None, headers: dict | None = None) -> bytes:
        url = urllib.parse.urljoin(self.base_url + "/", path_or_url)
        req_headers = {"User-Agent": USER_AGENT}
        if headers:
            req_headers.update(headers)
        req = urllib.request.Request(url, data=data, headers=req_headers)
        with self.opener.open(req, timeout=60) as response:
            return response.read()

    def login(self) -> None:
        payload = urllib.parse.urlencode(
            {
                "os_username": self.username,
                "os_password": self.password,
                "os_destination": "/",
                "os_cookie": "true",
                "login": "Log in",
            }
        ).encode("utf-8")
        self.request(
            "/dologin.action",
            data=payload,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
        spaces = self.get_json(f"/rest/api/space/{SPACE_KEY}")
        if spaces.get("key") != SPACE_KEY:
            raise RuntimeError("Login did not provide access to the expected space.")

    def get_json(self, path_or_url: str) -> dict:
        return json_loads_bytes(self.request(path_or_url, headers={"Accept": "application/json"}))

    def download(self, path_or_url: str) -> bytes:
        return self.request(path_or_url)


@dataclass
class Attachment:
    id: str
    title: str
    media_type: str
    download: str
    local_path: Path | None = None


@dataclass
class Page:
    id: str
    title: str
    web_url: str
    version: int | None
    updated_at: str | None
    ancestors: list[str] = field(default_factory=list)
    body_view: str = ""
    body_storage: str = ""
    attachments: list[Attachment] = field(default_factory=list)
    local_md: Path | None = None
    depth: int = 0


class MarkdownConverter(HTMLParser):
    def __init__(self, rewrite_link: Callable[[str], str], rewrite_asset: Callable[[str, str | None], str]):
        super().__init__(convert_charrefs=False)
        self.rewrite_link = rewrite_link
        self.rewrite_asset = rewrite_asset
        self.parts: list[str] = []
        self.list_stack: list[str] = []
        self.href_stack: list[tuple[str, int]] = []
        self.skip_stack: list[str] = []
        self.in_pre = False
        self.in_code = False
        self.table: list[list[str]] | None = None
        self.row: list[str] | None = None
        self.cell: list[str] | None = None

    def convert(self, html_text: str) -> str:
        self.feed(html_text or "")
        self.close()
        md = "".join(self.parts)
        md = re.sub(r"[ \t]+\n", "\n", md)
        md = re.sub(r"\n{4,}", "\n\n\n", md)
        return md.strip() + "\n"

    def append(self, value: str) -> None:
        if not value:
            return
        if self.cell is not None:
            self.cell.append(value)
        else:
            self.parts.append(value)

    def block(self) -> None:
        target = self.cell if self.cell is not None else self.parts
        current = "".join(target)
        if current and not current.endswith("\n\n"):
            if current.endswith("\n"):
                target.append("\n")
            else:
                target.append("\n\n")

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attrs_dict = {key.lower(): value for key, value in attrs}
        tag = tag.lower()
        if tag in {"script", "style", "noscript"}:
            self.skip_stack.append(tag)
            return
        if self.skip_stack:
            return
        if tag in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            self.block()
            self.append("#" * int(tag[1]) + " ")
        elif tag in {"p", "div", "section", "article"}:
            self.block()
        elif tag == "br":
            self.append("\n")
        elif tag in {"strong", "b"}:
            self.append("**")
        elif tag in {"em", "i"}:
            self.append("*")
        elif tag == "code" and not self.in_pre:
            self.in_code = True
            self.append("`")
        elif tag == "pre":
            self.block()
            self.in_pre = True
            self.append("```text\n")
        elif tag in {"ul", "ol"}:
            self.block()
            self.list_stack.append(tag)
        elif tag == "li":
            marker = "1." if self.list_stack and self.list_stack[-1] == "ol" else "-"
            indent = "  " * max(0, len(self.list_stack) - 1)
            self.append(f"{indent}{marker} ")
        elif tag == "blockquote":
            self.block()
            self.append("> ")
        elif tag == "a":
            href = attrs_dict.get("href") or ""
            self.href_stack.append((self.rewrite_link(href), len(self.parts)))
            self.append("[")
        elif tag == "img":
            src = attrs_dict.get("src") or ""
            alt = attrs_dict.get("alt") or attrs_dict.get("title") or ""
            self.append(f"![{escape_md(alt)}]({self.rewrite_asset(src, attrs_dict.get('data-linked-resource-id'))})")
        elif tag == "table":
            self.block()
            self.table = []
        elif tag == "tr" and self.table is not None:
            self.row = []
        elif tag in {"td", "th"} and self.row is not None:
            self.cell = []

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if self.skip_stack:
            if self.skip_stack[-1] == tag:
                self.skip_stack.pop()
            return
        if tag in {"h1", "h2", "h3", "h4", "h5", "h6", "p", "div", "section", "article"}:
            self.block()
        elif tag in {"strong", "b"}:
            self.append("**")
        elif tag in {"em", "i"}:
            self.append("*")
        elif tag == "code" and self.in_code:
            self.append("`")
            self.in_code = False
        elif tag == "pre" and self.in_pre:
            self.append("\n```\n\n")
            self.in_pre = False
        elif tag in {"ul", "ol"} and self.list_stack:
            self.list_stack.pop()
            self.block()
        elif tag == "li":
            self.append("\n")
        elif tag == "a" and self.href_stack:
            href, _ = self.href_stack.pop()
            self.append(f"]({href})")
        elif tag in {"td", "th"} and self.cell is not None and self.row is not None:
            value = re.sub(r"\s+", " ", "".join(self.cell)).strip()
            self.row.append(value)
            self.cell = None
        elif tag == "tr" and self.table is not None and self.row is not None:
            if self.row:
                self.table.append(self.row)
            self.row = None
        elif tag == "table" and self.table is not None:
            self.parts.append(render_table(self.table))
            self.table = None
            self.block()

    def handle_data(self, data: str) -> None:
        if self.skip_stack:
            return
        value = html.unescape(data)
        if not self.in_pre:
            value = re.sub(r"\s+", " ", value)
        self.append(value)

    def handle_entityref(self, name: str) -> None:
        self.handle_data(f"&{name};")

    def handle_charref(self, name: str) -> None:
        self.handle_data(f"&#{name};")


def escape_md(value: str) -> str:
    return (value or "").replace("[", "\\[").replace("]", "\\]")


def render_table(rows: list[list[str]]) -> str:
    rows = [row for row in rows if any(cell for cell in row)]
    if not rows:
        return ""
    width = max(len(row) for row in rows)
    rows = [row + [""] * (width - len(row)) for row in rows]
    escaped = [[cell.replace("|", "\\|") for cell in row] for row in rows]
    lines = ["\n"]
    lines.append("| " + " | ".join(escaped[0]) + " |\n")
    lines.append("| " + " | ".join(["---"] * width) + " |\n")
    for row in escaped[1:]:
        lines.append("| " + " | ".join(row) + " |\n")
    lines.append("\n")
    return "".join(lines)


def confluence_next_path(result: dict) -> str | None:
    links = result.get("_links") or {}
    return links.get("next")


def paged_get(client: ConfluenceClient, path: str) -> Iterable[dict]:
    current = path
    while current:
        result = client.get_json(current)
        for item in result.get("results", []):
            yield item
        current = confluence_next_path(result)


def page_from_json(item: dict, base_url: str) -> Page:
    links = item.get("_links") or {}
    version = item.get("version") or {}
    ancestors = [str(a.get("id")) for a in item.get("ancestors", []) if a.get("id")]
    return Page(
        id=str(item["id"]),
        title=item.get("title") or str(item["id"]),
        web_url=urllib.parse.urljoin(base_url + "/", links.get("webui", "")),
        version=version.get("number"),
        updated_at=version.get("when"),
        ancestors=ancestors,
        body_view=((item.get("body") or {}).get("view") or {}).get("value") or "",
        body_storage=((item.get("body") or {}).get("storage") or {}).get("value") or "",
    )


def attachment_from_json(item: dict) -> Attachment:
    links = item.get("_links") or {}
    metadata = item.get("metadata") or {}
    media_type = metadata.get("mediaType") or ""
    return Attachment(
        id=str(item.get("id")),
        title=item.get("title") or str(item.get("id")),
        media_type=media_type,
        download=links.get("download") or "",
    )


def discover_pages(client: ConfluenceClient, root_id: str) -> dict[str, Page]:
    body_expand = "body.view,body.storage,version,ancestors"
    root = page_from_json(client.get_json(f"/rest/api/content/{root_id}?expand={body_expand}"), client.base_url)
    pages = {root.id: root}
    cql = urllib.parse.quote(f"ancestor={root_id} and type=page", safe="")
    path = f"/rest/api/content/search?cql={cql}&limit=200&expand={body_expand}"
    for item in paged_get(client, path):
        page = page_from_json(item, client.base_url)
        pages[page.id] = page
    return pages


def add_attachments(client: ConfluenceClient, pages: dict[str, Page]) -> None:
    for page in pages.values():
        path = f"/rest/api/content/{page.id}/child/attachment?limit=200&expand=metadata,version"
        page.attachments = [attachment_from_json(item) for item in paged_get(client, path)]


def page_sort_key(page: Page, pages: dict[str, Page]) -> tuple:
    names = []
    for ancestor_id in page.ancestors:
        if ancestor_id in pages:
            names.append(pages[ancestor_id].title)
    names.append(page.title)
    return tuple(natural_key(name) for name in names)


def natural_key(value: str) -> list[object]:
    return [int(part) if part.isdigit() else part.casefold() for part in re.split(r"(\d+)", value)]


def assign_paths(pages: dict[str, Page], output_dir: Path, root_id: str) -> None:
    pages_dir = output_dir / "pages"
    for page in sorted(pages.values(), key=lambda p: len(p.ancestors)):
        relevant_ancestors = [pages[a] for a in page.ancestors if a in pages and a != page.id]
        if page.id == root_id:
            segments = [ensure_suffix(safe_segment(page.title), page.id)]
        else:
            segments = [ensure_suffix(safe_segment(a.title), a.id) for a in relevant_ancestors]
            segments.append(ensure_suffix(safe_segment(page.title), page.id))
        page_dir = pages_dir.joinpath(*segments)
        page.local_md = page_dir / "index.md"
        page.depth = len(segments) - 1


def download_attachments(client: ConfluenceClient, pages: dict[str, Page], output_dir: Path) -> tuple[int, list[str]]:
    failures: list[str] = []
    count = 0
    for page in pages.values():
        for attachment in page.attachments:
            if not attachment.download:
                continue
            local_dir = output_dir / "assets" / page.id
            local_name = safe_segment(attachment.title, attachment.id)
            attachment.local_path = local_dir / local_name
            local_dir.mkdir(parents=True, exist_ok=True)
            try:
                attachment.local_path.write_bytes(client.download(attachment.download))
                count += 1
            except Exception as exc:  # noqa: BLE001
                failures.append(f"{page.id}/{attachment.title}: {exc}")
    return count, failures


def rel_link(source: Path, target: Path) -> str:
    relative = os.path.relpath(target, source.parent)
    return PurePosixPath(relative.replace(os.sep, "/")).as_posix()


def make_rewriters(page: Page, pages: dict[str, Page], output_dir: Path) -> tuple[Callable[[str], str], Callable[[str, str | None], str]]:
    page_id_to_md = {pid: p.local_md for pid, p in pages.items() if p.local_md}
    title_to_md = {p.title: p.local_md for p in pages.values() if p.local_md}
    attachment_lookup: dict[tuple[str, str], Path] = {}
    for p in pages.values():
        for attachment in p.attachments:
            if attachment.local_path:
                attachment_lookup[(p.id, attachment.title)] = attachment.local_path

    def rewrite_link(href: str) -> str:
        if not href:
            return ""
        parsed = urllib.parse.urlparse(urllib.parse.urljoin(BASE_URL + "/", href))
        query = urllib.parse.parse_qs(parsed.query)
        page_id = (query.get("pageId") or query.get("src.context.pageId") or [None])[0]
        if page_id and page_id in page_id_to_md and page.local_md:
            return rel_link(page.local_md, page_id_to_md[page_id])
        if f"/display/{SPACE_KEY}/" in parsed.path and page.local_md:
            title_part = urllib.parse.unquote(parsed.path.rsplit("/", 1)[-1]).replace("+", " ")
            target = title_to_md.get(title_part)
            if target:
                return rel_link(page.local_md, target)
        asset = local_asset_for_url(parsed, attachment_lookup)
        if asset and page.local_md:
            return rel_link(page.local_md, asset)
        if parsed.netloc == urllib.parse.urlparse(BASE_URL).netloc:
            return urllib.parse.urlunparse(parsed)
        return href

    def rewrite_asset(src: str, linked_resource_id: str | None) -> str:
        if not src:
            return ""
        parsed = urllib.parse.urlparse(urllib.parse.urljoin(BASE_URL + "/", src))
        asset = local_asset_for_url(parsed, attachment_lookup)
        if asset and page.local_md:
            return rel_link(page.local_md, asset)
        return urllib.parse.urlunparse(parsed)

    return rewrite_link, rewrite_asset


def local_asset_for_url(parsed: urllib.parse.ParseResult, attachments: dict[tuple[str, str], Path]) -> Path | None:
    match = re.search(r"/download/attachments/(\d+)/([^/?#]+)", parsed.path)
    if not match:
        return None
    page_id, raw_name = match.groups()
    decoded = urllib.parse.unquote(raw_name)
    return attachments.get((page_id, decoded))


def write_pages(pages: dict[str, Page], output_dir: Path, root_id: str) -> None:
    for page in sorted(pages.values(), key=lambda p: page_sort_key(p, pages)):
        if not page.local_md:
            continue
        page.local_md.parent.mkdir(parents=True, exist_ok=True)
        rewrite_link, rewrite_asset = make_rewriters(page, pages, output_dir)
        body = MarkdownConverter(rewrite_link, rewrite_asset).convert(page.body_view)
        frontmatter = [
            "---",
            f'title: "{page.title.replace(chr(34), chr(92) + chr(34))}"',
            f"confluence_page_id: {page.id}",
            f"confluence_url: {page.web_url}",
            f"version: {page.version if page.version is not None else ''}",
            f"updated_at: {page.updated_at or ''}",
            "---",
            "",
        ]
        page.local_md.write_text("\n".join(frontmatter) + body, encoding="utf-8")
    write_readme(pages, output_dir, root_id)
    write_manifest(pages, output_dir, root_id)


def write_readme(pages: dict[str, Page], output_dir: Path, root_id: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    root = pages[root_id]
    lines = [
        "# Sichuan University AI Section",
        "",
        f"- Source: {root.web_url}",
        f"- Synced at: {now_iso()}",
        f"- Pages: {len(pages)}",
        "",
        "## Navigation",
        "",
    ]
    for page in sorted(pages.values(), key=lambda p: page_sort_key(p, pages)):
        if not page.local_md:
            continue
        indent = "  " * page.depth
        lines.append(f"{indent}- [{page.title}]({rel_link(output_dir / 'README.md', page.local_md)})")
    lines.append("")
    output_dir.joinpath("README.md").write_text("\n".join(lines), encoding="utf-8")


def write_manifest(pages: dict[str, Page], output_dir: Path, root_id: str) -> None:
    manifest = {
        "source": BASE_URL,
        "space_key": SPACE_KEY,
        "root_page_id": root_id,
        "synced_at": now_iso(),
        "page_count": len(pages),
        "pages": [
            {
                "id": page.id,
                "title": page.title,
                "url": page.web_url,
                "version": page.version,
                "updated_at": page.updated_at,
                "depth": page.depth,
                "local_markdown": str(page.local_md.relative_to(output_dir)).replace(os.sep, "/") if page.local_md else None,
                "attachments": [
                    {
                        "id": attachment.id,
                        "title": attachment.title,
                        "media_type": attachment.media_type,
                        "local_path": str(attachment.local_path.relative_to(output_dir)).replace(os.sep, "/")
                        if attachment.local_path
                        else None,
                    }
                    for attachment in page.attachments
                ],
            }
            for page in sorted(pages.values(), key=lambda p: page_sort_key(p, pages))
        ],
    }
    output_dir.joinpath("manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def validate(output_dir: Path, pages: dict[str, Page]) -> list[str]:
    warnings: list[str] = []
    missing = [p.id for p in pages.values() if not p.local_md or not p.local_md.exists()]
    if missing:
        warnings.append(f"Missing markdown files for pages: {', '.join(missing[:10])}")
    for page in pages.values():
        if not page.local_md or not page.local_md.exists():
            continue
        content = page.local_md.read_text(encoding="utf-8")
        for link in re.findall(r"\]\(([^)]+)\)", content):
            if re.match(r"^[a-z]+://", link) or link.startswith("#") or link.startswith("mailto:"):
                continue
            target = (page.local_md.parent / urllib.parse.unquote(link.split("#", 1)[0])).resolve()
            if link.split("#", 1)[0] and not target.exists():
                warnings.append(f"Broken local link in {page.local_md}: {link}")
                if len(warnings) >= 20:
                    return warnings
    return warnings


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=BASE_URL)
    parser.add_argument("--root-page-id", default=AI_PAGE_ID)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--username", default=os.environ.get("WIKI_USERNAME"))
    parser.add_argument("--password", default=os.environ.get("WIKI_PASSWORD"))
    parser.add_argument("--include-assets", action="store_true", help="Download attachments/images alongside markdown.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.username or not args.password:
        print("Set WIKI_USERNAME and WIKI_PASSWORD or pass --username/--password.", file=sys.stderr)
        return 2

    global BASE_URL
    BASE_URL = args.base_url.rstrip("/")

    started = time.time()
    client = ConfluenceClient(BASE_URL, args.username, args.password)
    print("Logging in...", flush=True)
    client.login()
    print("Discovering pages...", flush=True)
    pages = discover_pages(client, args.root_page_id)
    assign_paths(pages, args.output, args.root_page_id)
    print(f"Discovered {len(pages)} pages.", flush=True)
    attachment_count = 0
    failures: list[str] = []
    if args.include_assets:
        print("Reading attachments...", flush=True)
        add_attachments(client, pages)
        print("Downloading attachments...", flush=True)
        attachment_count, failures = download_attachments(client, pages, args.output)
    print("Writing markdown/manifest...", flush=True)
    write_pages(pages, args.output, args.root_page_id)
    warnings = validate(args.output, pages)

    summary = {
        "output": str(args.output.resolve()),
        "pages": len(pages),
        "attachments": attachment_count,
        "attachment_failures": failures[:20],
        "warnings": warnings[:20],
        "elapsed_seconds": round(time.time() - started, 2),
    }
    args.output.joinpath("sync-summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
