"""Gather the files of the Hugging Face Space in web/.space/repo. `npm run space` builds the
page first, into web/.space/page."""
from __future__ import annotations

import gzip
import io
import shutil
import tarfile
from concurrent.futures import ThreadPoolExecutor

from .registry import CHECKPOINT, FEEDERS, ROOT

WEB = ROOT / "web"
_PACKED = {".html", ".js", ".css", ".json", ".svg", ""}      # "" is _headers


def build(page=WEB / ".space" / "page", out=WEB / ".space" / "repo"):
    missing = [name for name in FEEDERS if not (page / "feeders" / name / "base.json").is_file()]
    if missing or not (page / "feeders" / "index.json").is_file():
        raise SystemExit(f"The page lacks the files of {len(missing)} networks. Run `npm run data` first.")
    shutil.rmtree(out, ignore_errors=True)
    for path in [*sorted((ROOT / "model" / "threephupffm").glob("*.py")), CHECKPOINT, *sorted((WEB / "service").glob("*.py")),
                 WEB / "service" / "requirements.txt", *(WEB / f"{name}.json" for name in ("feeders", "generated", "presets"))]:
        target = out / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    for name in ("Dockerfile", "README.md"):
        shutil.copyfile(WEB / "space" / name, out / name)
    with tarfile.open(out / "networks.tar.gz", "w:gz", compresslevel=6) as archive:
        for path in [*(entry.path for entry in FEEDERS.values()), *sorted((ROOT / "networks" / "converter").glob("*.py"))]:
            archive.add(path, path.relative_to(ROOT), filter=_plain)
    files = sorted(path for path in page.rglob("*") if path.is_file() and not path.name.startswith("."))
    with tarfile.open(out / "site.tar", "w") as archive, ThreadPoolExecutor() as pool:
        for path, (name, body) in zip(files, pool.map(_pack, files)):
            info = tarfile.TarInfo(str(path.relative_to(page).with_name(name)))
            info.size = len(body)
            archive.addfile(info, io.BytesIO(body))
    return out


def _pack(path):
    body = path.read_bytes()
    return (f"{path.name}.gz", gzip.compress(body, 9, mtime=0)) if path.suffix in _PACKED else (path.name, body)


def _plain(info):
    """Without the name of the user who builds it."""
    info.uid = info.gid = info.mtime = 0
    info.uname = info.gname = ""
    info.mode = 0o644
    return info


if __name__ == "__main__":
    folder = build()
    size = sum(path.stat().st_size for path in folder.rglob("*") if path.is_file())
    print(f"{folder.relative_to(ROOT)}: {size / 1e6:.0f} MB")
