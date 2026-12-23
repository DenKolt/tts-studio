"""Параллельная докачка ВСЕХ моделей Silero и Piper для всех языков с проверкой размеров и повторами."""

from __future__ import annotations

import json
import os
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import yaml

BASE_DIR = Path(__file__).resolve().parent
PIPER_DIR = BASE_DIR / "models" / "piper"
SILERO_DIR = BASE_DIR / "models" / "silero"
PIPER_HF_BASE = "https://huggingface.co/rhasspy/piper-voices/resolve/main/"
REPORT_PATH = BASE_DIR / "download_report.json"

_print_lock = threading.Lock()


def log(msg: str) -> None:
    with _print_lock:
        print(msg, flush=True)


def download_file(
    url: str,
    dst: Path,
    expected_size: int = 0,
    retries: int = 4,
    timeout: int = 90,
) -> tuple[bool, int, str]:
    """Скачивает файл атомарно через .part с докачкой (Range) и повторами."""
    if dst.exists():
        cur = dst.stat().st_size
        if expected_size > 0 and cur == expected_size:
            return True, 0, "skip"
        if expected_size == 0 and cur > 1024:
            return True, 0, "skip"

    tmp = Path(str(dst) + ".part")
    last_err = ""
    for attempt in range(1, retries + 1):
        try:
            existing = tmp.stat().st_size if tmp.exists() else 0
            headers = {"User-Agent": "TTS-Studio-Downloader/1.0"}
            mode = "wb"
            if existing > 0 and (expected_size == 0 or existing < expected_size):
                headers["Range"] = f"bytes={existing}-"
                mode = "ab"
            else:
                existing = 0

            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status = getattr(resp, "status", 200)
                if mode == "ab" and status == 200:
                    # Server ignored Range, restart file
                    mode = "wb"
                    existing = 0

                downloaded_now = 0
                with open(tmp, mode) as out:
                    while True:
                        chunk = resp.read(256 * 1024)
                        if not chunk:
                            break
                        out.write(chunk)
                        downloaded_now += len(chunk)

            final_size = tmp.stat().st_size
            if expected_size > 0 and final_size != expected_size:
                raise IOError(f"Размер не совпал: {final_size} != {expected_size}")
            if final_size < 512:
                raise IOError(f"Подозрительно малый файл: {final_size} байт")

            tmp.replace(dst)
            return True, downloaded_now, "ok"
        except urllib.error.HTTPError as exc:
            if exc.code == 416 and tmp.exists():
                tmp.unlink(missing_ok=True)
            last_err = f"HTTP {exc.code}: {exc.reason}"
            if exc.code in (404, 403, 410):
                break
        except Exception as exc:
            last_err = str(exc)

        time.sleep(min(10, 1.5 * attempt))

    return False, 0, last_err


def collect_silero_tasks() -> list[tuple[str, str, Path, int]]:
    sy = SILERO_DIR / "models.yml"
    data = yaml.safe_load(sy.read_text(encoding="utf-8")) or {}
    seen: dict[str, tuple[str, str, Path, int]] = {}
    for lang, models in (data.get("tts_models") or {}).items():
        if not isinstance(models, dict):
            continue
        for mname, minfo in models.items():
            if not isinstance(minfo, dict):
                continue
            pkg = (minfo.get("latest") or {}).get("package")
            if not pkg:
                continue
            fname = os.path.basename(str(pkg))
            if fname not in seen:
                seen[fname] = (f"silero/{lang}/{mname}", str(pkg), SILERO_DIR / fname, 0)
    return list(seen.values())


def collect_piper_tasks() -> list[tuple[str, str, Path, int]]:
    pj = PIPER_DIR / "voices.json"
    pv = json.loads(pj.read_text(encoding="utf-8"))
    tasks: list[tuple[str, str, Path, int]] = []
    for key, info in pv.items():
        for rel, meta in (info.get("files") or {}).items():
            if not (rel.endswith(".onnx") or rel.endswith(".onnx.json")):
                continue
            fname = os.path.basename(rel)
            sz = int((meta or {}).get("size_bytes", 0))
            tasks.append((f"piper/{key}", PIPER_HF_BASE + urllib.parse.quote(rel, safe="/"), PIPER_DIR / fname, sz))
    return tasks


def run_batch(
    name: str,
    tasks: list[tuple[str, str, Path, int]],
    workers: int,
) -> dict[str, object]:
    t0 = time.time()
    total = len(tasks)
    ok = 0
    skipped = 0
    bytes_dl = 0
    failed: list[dict[str, str]] = []
    done = 0

    log(f"=== {name}: старт ({total} файлов, {workers} потоков) ===")
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {
            ex.submit(download_file, url, dst, sz): (label, url, dst)
            for label, url, dst, sz in tasks
        }
        for fut in as_completed(futs):
            label, url, dst = futs[fut]
            success, nbytes, status = fut.result()
            done += 1
            bytes_dl += nbytes
            if success:
                if status == "skip":
                    skipped += 1
                else:
                    ok += 1
            else:
                failed.append({"label": label, "file": dst.name, "url": url, "error": status})
                log(f"  [FAIL] {dst.name}: {status}")

            if done % 20 == 0 or done == total:
                elapsed = max(0.1, time.time() - t0)
                speed_mb = (bytes_dl / 1048576) / elapsed
                log(
                    f"  [{name}] {done}/{total} | новых={ok}, проп={skipped}, "
                    f"ошибок={len(failed)} | {bytes_dl / 1073741824:.2f} ГБ | {speed_mb:.1f} МБ/с"
                )

    elapsed = round(time.time() - t0, 1)
    summary = {
        "batch": name,
        "total_files": total,
        "downloaded": ok,
        "skipped": skipped,
        "failed_count": len(failed),
        "downloaded_gb": round(bytes_dl / (1024**3), 3),
        "elapsed_sec": elapsed,
        "failed": failed,
    }
    log(
        f"=== {name}: готово за {elapsed}с | скачано={ok}, было={skipped}, "
        f"ошибок={len(failed)}, трафик={bytes_dl / 1073741824:.2f} ГБ ==="
    )
    return summary


def main() -> int:
    silero_tasks = collect_silero_tasks()
    piper_tasks = collect_piper_tasks()

    report = {
        "silero": run_batch("SILERO", silero_tasks, workers=4),
        "piper": run_batch("PIPER", piper_tasks, workers=6),
    }
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"Отчёт сохранён: {REPORT_PATH}")
    total_fail = report["silero"]["failed_count"] + report["piper"]["failed_count"]
    return 0 if total_fail == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
