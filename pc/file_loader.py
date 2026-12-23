"""Загрузчик текста из файлов разных форматов."""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

SUPPORTED_EXTENSIONS = [
    ".txt",
    ".md",
    ".rtf",
    ".docx",
    ".pdf",
    ".fb2",
    ".epub",
    ".html",
    ".htm",
    ".srt",
    ".zip",
    ".csv",
    ".json",
    ".xml",
    ".log",
]

FILE_DIALOG_FILTER = (
    "Все поддерживаемые (*.txt *.md *.rtf *.docx *.pdf *.fb2 *.epub *.zip *.html *.htm *.srt *.csv *.json *.xml *.log);;"
    "Текстовые файлы (*.txt *.md *.log *.csv);;"
    "Документы Word / RTF (*.docx *.rtf);;"
    "PDF документы (*.pdf);;"
    "Электронные книги и архивы (*.fb2 *.epub *.zip);;"
    "Веб и субтитры (*.html *.htm *.srt);;"
    "Структурированные (*.json *.xml);;"
    "Все файлы (*.*)"
)


def _read_text_with_fallback(path: Path) -> str:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "utf-8", "cp1251", "windows-1251", "koi8-r", "utf-16", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _clean_whitespace(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _read_docx(path: Path) -> str:
    from docx import Document

    doc = Document(str(path))
    parts: list[str] = []
    for p in doc.paragraphs:
        txt = p.text.strip()
        if txt:
            parts.append(txt)
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                parts.append(" — ".join(cells))
    return "\n\n".join(parts)


def _read_pdf(path: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages: list[str] = []
    for page in reader.pages:
        txt = (page.extract_text() or "").strip()
        if txt:
            pages.append(txt)
    return "\n\n".join(pages)


def _read_rtf(path: Path) -> str:
    from striprtf.striprtf import rtf_to_text

    raw = _read_text_with_fallback(path)
    return rtf_to_text(raw)


def _read_fb2(path: Path) -> str:
    raw = path.read_bytes()
    root = ET.fromstring(raw)
    ns_strip = lambda tag: tag.split("}", 1)[-1] if "}" in tag else tag

    paragraphs: list[str] = []
    for body in root.iter():
        if ns_strip(body.tag) == "body":
            name_attr = body.attrib.get("name", "")
            if name_attr == "notes":
                continue
            for elem in body.iter():
                t = ns_strip(elem.tag)
                if t in ("p", "v", "subtitle", "text-author"):
                    txt = "".join(elem.itertext()).strip()
                    if txt:
                        paragraphs.append(txt)
    return "\n\n".join(paragraphs)


def _read_epub(path: Path) -> str:
    from bs4 import BeautifulSoup

    chapters: list[str] = []
    with zipfile.ZipFile(path, "r") as zf:
        names = zf.namelist()
        ordered_files: list[str] = []

        # Attempt to follow OPF spine order
        opf_files = [n for n in names if n.lower().endswith(".opf")]
        if opf_files:
            opf_path = opf_files[0]
            opf_dir = str(Path(opf_path).parent).replace("\\", "/")
            if opf_dir == ".":
                opf_dir = ""
            try:
                root = ET.fromstring(zf.read(opf_path))
                ns = lambda tag: tag.split("}", 1)[-1] if "}" in tag else tag
                manifest: dict[str, str] = {}
                spine_ids: list[str] = []
                for el in root.iter():
                    if ns(el.tag) == "item":
                        item_id = el.attrib.get("id")
                        href = el.attrib.get("href")
                        if item_id and href:
                            full = f"{opf_dir}/{href}".lstrip("/") if opf_dir else href
                            manifest[item_id] = full
                    elif ns(el.tag) == "itemref":
                        idref = el.attrib.get("idref")
                        if idref:
                            spine_ids.append(idref)
                for sid in spine_ids:
                    if sid in manifest and manifest[sid] in names:
                        ordered_files.append(manifest[sid])
            except Exception:
                ordered_files = []

        if not ordered_files:
            ordered_files = sorted(
                n for n in names if n.lower().endswith((".xhtml", ".html", ".htm"))
            )

        for fname in ordered_files:
            if not fname.lower().endswith((".xhtml", ".html", ".htm")):
                continue
            raw = zf.read(fname)
            soup = BeautifulSoup(raw, "lxml")
            for tag in soup(["script", "style"]):
                tag.decompose()
            text = soup.get_text("\n")
            text = _clean_whitespace(text)
            if text:
                chapters.append(text)

    return "\n\n".join(chapters)


def _read_html(path: Path) -> str:
    from bs4 import BeautifulSoup

    raw = _read_text_with_fallback(path)
    soup = BeautifulSoup(raw, "lxml")
    for tag in soup(["script", "style", "nav", "footer", "noscript"]):
        tag.decompose()
    return soup.get_text("\n")


def _read_srt(path: Path) -> str:
    import srt

    raw = _read_text_with_fallback(path)
    subs = list(srt.parse(raw))
    lines = [re.sub(r"<[^>]+>", "", s.content).strip() for s in subs]
    return "\n".join(line for line in lines if line)


def _read_json(path: Path) -> str:
    raw = _read_text_with_fallback(path)
    data = json.loads(raw)

    def extract(obj: object) -> list[str]:
        out: list[str] = []
        if isinstance(obj, str) and obj.strip():
            out.append(obj.strip())
        elif isinstance(obj, list):
            for item in obj:
                out.extend(extract(item))
        elif isinstance(obj, dict):
            for v in obj.values():
                out.extend(extract(v))
        return out

    return "\n".join(extract(data))


def _read_xml(path: Path) -> str:
    raw = _read_text_with_fallback(path)
    try:
        root = ET.fromstring(raw)
        texts = [t.strip() for t in root.itertext() if t and t.strip()]
        return "\n".join(texts)
    except ET.ParseError:
        return raw


def _read_zip(path: Path) -> str:
    import tempfile

    with zipfile.ZipFile(path, "r") as zf:
        names = [n for n in zf.namelist() if not n.endswith("/")]
        for ext in (".fb2", ".epub", ".docx", ".rtf", ".pdf", ".txt", ".md", ".html", ".htm", ".srt"):
            matches = [n for n in names if n.lower().endswith(ext)]
            if matches:
                inner = matches[0]
                suffix = Path(inner).suffix.lower() or ext
                with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
                    tmp_path = Path(tf.name)
                    tf.write(zf.read(inner))
                try:
                    return load_text_file(tmp_path)
                finally:
                    tmp_path.unlink(missing_ok=True)
    raise ValueError(f"В архиве {path.name} не найдено поддерживаемых книг/текстов.")


def load_text_file(file_path: str | Path) -> str:
    """Читает текст из файла поддерживаемого формата и возвращает очищенную строку."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Файл не найден: {path}")

    ext = path.suffix.lower()
    if ext == ".zip":
        text = _read_zip(path)
    elif ext == ".docx":
        text = _read_docx(path)
    elif ext == ".pdf":
        text = _read_pdf(path)
    elif ext == ".rtf":
        text = _read_rtf(path)
    elif ext == ".fb2":
        text = _read_fb2(path)
    elif ext == ".epub":
        text = _read_epub(path)
    elif ext in (".html", ".htm"):
        text = _read_html(path)
    elif ext == ".srt":
        text = _read_srt(path)
    elif ext == ".json":
        text = _read_json(path)
    elif ext == ".xml":
        text = _read_xml(path)
    else:
        text = _read_text_with_fallback(path)

    return _clean_whitespace(text)
