from __future__ import annotations

import shutil
import subprocess
import tarfile
import zipfile
from pathlib import Path


ARCHIVE_SUFFIXES = (".zip", ".tar", ".tgz", ".tar.gz", ".tar.zst", ".tar.zstd")


def is_archive(path: str | Path) -> bool:
    name = Path(path).name.lower()
    return any(name.endswith(suffix) for suffix in ARCHIVE_SUFFIXES)


def discover_archives(root: str | Path) -> list[Path]:
    path = Path(root)
    if path.is_file():
        return [path] if is_archive(path) else []
    return sorted(item for item in path.rglob("*") if item.is_file() and is_archive(item))


def extract_archives(paths: list[str | Path], output_root: str | Path) -> list[Path]:
    output = Path(output_root)
    output.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []
    for archive in [Path(path) for path in paths if is_archive(path)]:
        target = output / f"{_archive_base_name(archive)}_extracted"
        if target.exists() and any(target.rglob("*")):
            extracted.append(target)
            continue
        target.mkdir(parents=True, exist_ok=True)
        if archive.name.lower().endswith(".zip"):
            _extract_zip(archive, target)
        elif archive.name.lower().endswith((".tar", ".tgz", ".tar.gz")):
            _extract_tar(archive, target)
        elif archive.name.lower().endswith((".tar.zst", ".tar.zstd")):
            _extract_tar_zstd(archive, target)
        extracted.append(target)
    return extracted


def _extract_zip(archive: Path, target: Path) -> None:
    with zipfile.ZipFile(archive) as handle:
        for member in handle.infolist():
            _check_member_path(target, member.filename)
        handle.extractall(target)


def _extract_tar(archive: Path, target: Path) -> None:
    with tarfile.open(archive) as handle:
        members = handle.getmembers()
        for member in members:
            _check_member_path(target, member.name)
        handle.extractall(target, members=members)


def _extract_tar_zstd(archive: Path, target: Path) -> None:
    tar = shutil.which("tar")
    if not tar:
        raise RuntimeError("Extracting .tar.zstd requires system tar. Install tar/zstd or extract the archive manually.")
    commands = [
        ([tar, "--zstd", "-tf", str(archive)], [tar, "--zstd", "-xf", str(archive), "-C", str(target)]),
        ([tar, "-I", "zstd", "-tf", str(archive)], [tar, "-I", "zstd", "-xf", str(archive), "-C", str(target)]),
    ]
    listing: subprocess.CompletedProcess | None = None
    extract_command: list[str] | None = None
    for list_command, candidate_extract_command in commands:
        listing = subprocess.run(list_command, capture_output=True, text=True)
        if listing.returncode == 0:
            extract_command = candidate_extract_command
            break
    if listing is None or extract_command is None:
        raise RuntimeError(f"Unable to list .tar.zstd archive {archive}; install GNU tar with zstd support.")
    for member_name in listing.stdout.splitlines():
        _check_member_path(target, member_name)
    subprocess.run(extract_command, check=True)


def _check_member_path(target: Path, member_name: str) -> None:
    resolved_target = target.resolve()
    resolved_member = (target / member_name).resolve()
    if resolved_member != resolved_target and resolved_target not in resolved_member.parents:
        raise RuntimeError(f"Refusing to extract archive member outside target directory: {member_name}")


def _archive_base_name(path: Path) -> str:
    name = path.name
    for suffix in sorted(ARCHIVE_SUFFIXES, key=len, reverse=True):
        if name.lower().endswith(suffix):
            return name[: -len(suffix)]
    return path.stem
