#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from realrf_fm.fetchers import discover_source_links, download_report_links, write_link_report
from realrf_fm.sources import MEASURED_SOURCES


def main() -> None:
    parser = argparse.ArgumentParser(description="Discover official measured-RF dataset links for RealRF-FM.")
    parser.add_argument("--source", required=True, choices=sorted(MEASURED_SOURCES), help="Measured dataset source name.")
    parser.add_argument("--out", default=None, help="JSON link report path.")
    parser.add_argument("--timeout", type=int, default=30)
    parser.add_argument("--follow-pages", action="store_true", help="Also scan bounded dataset landing pages discovered from the source page.")
    parser.add_argument("--max-follow-pages", type=int, default=20)
    parser.add_argument("--download", action="store_true", help="Download only direct/repository-file links from the report.")
    parser.add_argument("--download-root", default="data/realrf_fm/raw", help="Root directory used with --download.")
    parser.add_argument("--max-downloads", type=int, default=None, help="Limit the number of downloaded file links.")
    args = parser.parse_args()

    output = args.out or f"data/manifests/{args.source}_source_links.json"
    report = discover_source_links(
        args.source,
        timeout=args.timeout,
        follow_dataset_pages=args.follow_pages,
        max_follow_pages=args.max_follow_pages,
    )
    write_link_report(report, output)
    print(json.dumps({"report": output, "downloadable_count": report["downloadable_count"], "pages_scanned": report["pages_scanned"]}, indent=2))
    if args.download:
        target_dir = Path(args.download_root) / args.source
        downloaded = download_report_links(report, target_dir, max_downloads=args.max_downloads)
        print(json.dumps({"downloaded": [str(path) for path in downloaded], "target_dir": str(target_dir)}, indent=2))


if __name__ == "__main__":
    main()
