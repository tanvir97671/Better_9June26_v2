from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path

from .adapters import download_urls
from .sources import MEASURED_SOURCES


DATA_FILE_SUFFIXES = (
    ".zip",
    ".tar",
    ".tgz",
    ".tar.gz",
    ".tar.zst",
    ".tar.zstd",
    ".zst",
    ".zstd",
    ".npz",
    ".npy",
    ".h5",
    ".hdf5",
    ".mat",
    ".csv",
    ".bin",
    ".dat",
    ".sigmf-data",
    ".sigmf-meta",
)


@dataclass(frozen=True)
class LinkCandidate:
    url: str
    source_page: str
    kind: str
    reason: str
    text: str = ""


class _AnchorParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[tuple[str, str]] = []
        self._active_href: str | None = None
        self._active_text: list[str] = []

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag.lower() != "a":
            return
        attrs_dict = {name.lower(): value for name, value in attrs if value is not None}
        href = attrs_dict.get("href")
        if href:
            self._active_href = href
            self._active_text = []

    def handle_data(self, data: str) -> None:
        if self._active_href is not None:
            self._active_text.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "a" and self._active_href is not None:
            text = " ".join(part.strip() for part in self._active_text if part.strip())
            self.links.append((self._active_href, text))
            self._active_href = None
            self._active_text = []


def built_in_download_urls(source_name: str) -> list[str]:
    return list(MEASURED_SOURCES[source_name].download_urls)


def discovery_pages(source_name: str) -> list[str]:
    spec = MEASURED_SOURCES[source_name]
    pages = list(spec.discovery_urls or ())
    if spec.url not in pages:
        pages.insert(0, spec.url)
    return pages


def discover_source_links(
    source_name: str,
    timeout: int = 30,
    delay_seconds: float = 0.2,
    follow_dataset_pages: bool = False,
    max_follow_pages: int = 20,
) -> dict:
    if source_name not in MEASURED_SOURCES:
        raise ValueError(f"Unknown measured source {source_name!r}. Known: {sorted(MEASURED_SOURCES)}")
    spec = MEASURED_SOURCES[source_name]
    candidates: list[LinkCandidate] = [
        LinkCandidate(url=url, source_page=spec.url, kind="direct_download", reason="catalogued_official_download")
        for url in spec.download_urls
    ]
    pages_scanned: list[str] = []
    page_errors: dict[str, str] = {}

    for page in discovery_pages(source_name):
        try:
            for candidate in discover_links_from_page(page, timeout=timeout):
                candidates.append(candidate)
            pages_scanned.append(page)
            if delay_seconds:
                time.sleep(delay_seconds)
        except (OSError, urllib.error.URLError, UnicodeDecodeError) as exc:
            page_errors[page] = str(exc)

    if follow_dataset_pages:
        followed = 0
        queued = [
            candidate.url
            for candidate in candidates
            if candidate.kind == "dataset_page" and _same_or_known_repository(candidate.url)
        ]
        seen_pages = set(pages_scanned)
        for page in queued:
            if followed >= max_follow_pages:
                break
            if page in seen_pages:
                continue
            seen_pages.add(page)
            try:
                for candidate in discover_links_from_page(page, timeout=timeout):
                    candidates.append(candidate)
                pages_scanned.append(page)
                followed += 1
                if delay_seconds:
                    time.sleep(delay_seconds)
            except (OSError, urllib.error.URLError, UnicodeDecodeError) as exc:
                page_errors[page] = str(exc)

    priority = {"direct_download": 0, "repository_file": 1, "dataset_page": 2}
    unique: dict[str, LinkCandidate] = {}
    for candidate in candidates:
        current = unique.get(candidate.url)
        if current is None or priority.get(candidate.kind, 99) < priority.get(current.kind, 99):
            unique[candidate.url] = candidate
    ordered = sorted(unique.values(), key=lambda item: (item.kind, item.url))
    return {
        "source": source_name,
        "source_spec": asdict(spec),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "pages_scanned": pages_scanned,
        "page_errors": page_errors,
        "downloadable_count": sum(1 for item in ordered if is_downloadable_candidate(item)),
        "links": [asdict(item) for item in ordered],
    }


def discover_links_from_page(page_url: str, timeout: int = 30) -> list[LinkCandidate]:
    request = urllib.request.Request(page_url, headers={"User-Agent": "RealRF-FM/1.0 measured-dataset-link-discovery"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        content_type = response.headers.get("content-type", "")
        body = response.read()
    if "html" not in content_type.lower() and not page_url.lower().endswith((".html", "/")):
        return []
    text = body.decode("utf-8", errors="ignore")
    parser = _AnchorParser()
    parser.feed(text)
    candidates: list[LinkCandidate] = []
    for href, link_text in parser.links:
        normalized = _normalize_url(page_url, href)
        if not normalized:
            continue
        kind, reason = classify_url(normalized, link_text)
        if kind:
            candidates.append(LinkCandidate(url=normalized, source_page=page_url, kind=kind, reason=reason, text=link_text))
    return candidates


def classify_url(url: str, link_text: str = "") -> tuple[str, str]:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        return "", ""
    lowered_path = urllib.parse.unquote(parsed.path).lower()
    lowered_url = urllib.parse.unquote(url).lower()
    lowered_text = link_text.lower()
    if any(token in lowered_path for token in ("/login", "/search", "/privacy", "/terms", "/contact")):
        return "", ""
    excluded_terms = ("ray tracing", "ray-tracing", "raytracing", "simulation", "synthetic", "generated")
    if any(term in lowered_url or term in lowered_text for term in excluded_terms):
        return "excluded_page", "excluded_from_main_measured_experiments"
    if any(lowered_path.endswith(suffix) for suffix in DATA_FILE_SUFFIXES):
        return "repository_file", "data_file_extension"
    if "/downloads/file_stream/" in lowered_path:
        return "repository_file", "repository_file_stream"
    if "github.com" in parsed.netloc and ("/releases/download/" in lowered_path or "/raw/" in lowered_path):
        return "repository_file", "github_release_or_raw"
    if "github.com" in parsed.netloc and "/releases/" in lowered_path:
        return "dataset_page", "github_release_page"
    page_markers = ("/dataset/", "/datasets/", "doi:", "doi.org/10.", "datadryad.org", "zenodo.org", "figshare.com")
    if any(marker in lowered_url or marker in lowered_text for marker in page_markers):
        return "dataset_page", "dataset_repository_or_landing_page"
    return "", ""


def is_downloadable_candidate(candidate: LinkCandidate | dict) -> bool:
    kind = candidate.kind if isinstance(candidate, LinkCandidate) else candidate.get("kind", "")
    return kind in {"direct_download", "repository_file"}


def selected_download_links(report: dict, max_downloads: int | None = None) -> list[str]:
    links = [item["url"] for item in report.get("links", []) if is_downloadable_candidate(item)]
    if max_downloads is not None:
        links = links[:max_downloads]
    return links


def write_link_report(report: dict, path: str | Path) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")


def download_report_links(report: dict, output_dir: str | Path, max_downloads: int | None = None) -> list[Path]:
    return download_urls(selected_download_links(report, max_downloads=max_downloads), output_dir)


def _normalize_url(page_url: str, href: str) -> str:
    href = href.strip()
    if not href or href.startswith(("#", "mailto:", "javascript:", "tel:")):
        return ""
    normalized = urllib.parse.urljoin(page_url, href)
    parsed = urllib.parse.urlparse(normalized)
    parsed = parsed._replace(fragment="")
    return urllib.parse.urlunparse(parsed)


def _same_or_known_repository(url: str) -> bool:
    host = urllib.parse.urlparse(url).netloc.lower()
    return any(token in host for token in ("aerpaw.org", "datadryad.org", "zenodo.org", "figshare.com", "data.mendeley.com"))
