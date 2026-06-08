#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
import sys
import urllib.parse
import urllib.request
from email.message import Message
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from realrf_fm.fetchers import selected_download_links


def main() -> None:
    parser = argparse.ArgumentParser(description="Plan reviewed measured-RF downloads without transferring dataset files.")
    parser.add_argument("--report", action="append", required=True, help="Source-link JSON report. Repeat per source.")
    parser.add_argument("--download-root", default="data/realrf_fm/raw")
    parser.add_argument("--out-json", default="data/manifests/download_plan.json")
    parser.add_argument("--out-csv", default="data/manifests/download_plan.csv")
    parser.add_argument("--out-script", default="data/manifests/download_measured_sources.sh")
    parser.add_argument("--max-downloads-per-report", type=int, default=None)
    parser.add_argument("--max-file-gb", type=float, default=50.0, help="Only include files up to this probed size in the generated shell script. Use 0 to disable.")
    parser.add_argument("--include-probe-errors", action="store_true", help="Include URLs with failed size probes in the generated shell script.")
    parser.add_argument("--timeout", type=int, default=20)
    args = parser.parse_args()

    rows = []
    commands = ["#!/usr/bin/env bash", "set -euo pipefail", ""]
    for report_path_raw in args.report:
        report_path = Path(report_path_raw)
        report = json.loads(report_path.read_text(encoding="utf-8"))
        source = report.get("source") or report_path.stem.replace("_source_links", "")
        links = selected_download_links(report, max_downloads=args.max_downloads_per_report)
        target_dir = Path(args.download_root) / source
        selected_indices: list[str] = []
        for idx, url in enumerate(links):
            meta = probe_url(url, timeout=args.timeout)
            include_in_script, skip_reason = _script_inclusion(meta, args.max_file_gb, args.include_probe_errors)
            row = {
                "source": source,
                "report": str(report_path),
                "index": idx,
                "url": url,
                "target_dir": str(target_dir),
                "filename": meta["filename"],
                "content_length_bytes": meta["content_length_bytes"],
                "content_length_gb": meta["content_length_gb"],
                "content_type": meta["content_type"],
                "probe_error": meta["error"],
                "include_in_script": include_in_script,
                "skip_reason": skip_reason,
            }
            rows.append(row)
            if include_in_script:
                selected_indices.append(str(idx))
        if selected_indices:
            commands.append(
                "python scripts/download_from_report.py "
                f"--report {shell_quote(_posix_path(report_path))} "
                f"--download-root {shell_quote(args.download_root)} "
                f"--indices {shell_quote(','.join(selected_indices))}"
            )
    _write_json(args.out_json, {"download_count": len(rows), "rows": rows})
    _write_csv(args.out_csv, rows)
    _write_script(args.out_script, commands)
    print(json.dumps({"download_count": len(rows), "out_json": args.out_json, "out_csv": args.out_csv, "out_script": args.out_script}, indent=2, sort_keys=True))


def probe_url(url: str, timeout: int = 20) -> dict:
    request = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "RealRF-FM/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            headers = response.headers
            length = int(headers.get("content-length") or 0)
            filename = _filename_from_headers(headers) or Path(urllib.parse.urlparse(response.url).path).name
            return {
                "filename": filename or "downloaded_rf_data",
                "content_length_bytes": length,
                "content_length_gb": length / (1024 ** 3) if length else "",
                "content_type": headers.get("content-type", ""),
                "error": "",
            }
    except Exception as exc:
        parsed_name = Path(urllib.parse.urlparse(url).path).name
        return {
            "filename": parsed_name or "downloaded_rf_data",
            "content_length_bytes": "",
            "content_length_gb": "",
            "content_type": "",
            "error": str(exc),
        }


def _filename_from_headers(headers: Message) -> str:
    disposition = headers.get("content-disposition", "")
    lower = disposition.lower()
    if "filename*=" in lower:
        value = disposition.split("filename*=", 1)[1].split(";", 1)[0].strip().strip('"')
        if "''" in value:
            value = value.split("''", 1)[1]
        return Path(urllib.parse.unquote(value)).name
    if "filename=" in lower:
        value = disposition.split("filename=", 1)[1].split(";", 1)[0].strip().strip('"')
        return Path(value).name
    return ""


def _write_json(path: str | Path, payload: dict) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _write_csv(path: str | Path, rows: list[dict]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _write_script(path: str | Path, commands: list[str]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(commands) + "\n", encoding="utf-8")


def _script_inclusion(meta: dict, max_file_gb: float, include_probe_errors: bool) -> tuple[bool, str]:
    if meta["error"] and not include_probe_errors:
        return False, "probe_error"
    content_type = str(meta.get("content_type") or "").lower()
    if "text/html" in content_type:
        return False, "html_page_not_dataset_file"
    size_gb = meta["content_length_gb"]
    if max_file_gb and isinstance(size_gb, float) and size_gb > max_file_gb:
        return False, f"larger_than_{max_file_gb:g}_gb"
    return True, ""


def _posix_path(path: Path) -> str:
    return str(path).replace("\\", "/")


def shell_quote(value: str) -> str:
    return "'" + value.replace("'", "'\"'\"'") + "'"


if __name__ == "__main__":
    main()
