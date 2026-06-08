#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from realrf_fm.adapters import download_urls
from realrf_fm.fetchers import selected_download_links


def main() -> None:
    parser = argparse.ArgumentParser(description="Download reviewed measured-RF links from a source-link report.")
    parser.add_argument("--report", required=True, help="JSON report from scripts/discover_source_links.py.")
    parser.add_argument("--download-root", default="data/realrf_fm/raw", help="Root raw-data directory.")
    parser.add_argument("--max-downloads", type=int, default=None)
    parser.add_argument("--indices", default="", help="Comma-separated selected downloadable-link indices from the report.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    report_path = Path(args.report)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    source = report.get("source") or report_path.stem.replace("_source_links", "")
    target_dir = Path(args.download_root) / source
    links = selected_download_links(report, max_downloads=args.max_downloads)
    if args.indices:
        wanted = {int(item.strip()) for item in args.indices.split(",") if item.strip()}
        links = [url for idx, url in enumerate(links) if idx in wanted]
    if args.dry_run:
        print(json.dumps({"source": source, "target_dir": str(target_dir), "links": links}, indent=2, sort_keys=True))
        return
    downloaded = download_urls(links, target_dir)
    print(json.dumps({"source": source, "target_dir": str(target_dir), "downloaded": [str(path) for path in downloaded]}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
