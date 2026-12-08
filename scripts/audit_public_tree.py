"""Read-only audit of a GitHub release tree before publication."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import re
import stat
import sys
from urllib.parse import unquote, urlsplit


FORBIDDEN_SUFFIXES = {
    '.wav', '.flac', '.mp3', '.ogg', '.opus', '.m4a', '.aac', '.aiff',
    '.pt', '.pth', '.ckpt', '.bin', '.safetensors', '.npy', '.npz',
    '.zip', '.tar', '.gz', '.tgz', '.bz2', '.xz', '.7z', '.rar', '.zst',
}
FORBIDDEN_DIRECTORIES = {
    '.git', '.venv', 'data', 'models', 'checkpoints', 'outputs', '__pycache__', '.vscode',
}
SECRET_FILENAMES = {'.netrc', '.pypirc', 'id_rsa', 'id_ed25519', 'credentials.json'}
TEXT_SUFFIXES = {
    '.md', '.py', '.txt', '.csv', '.tsv', '.json', '.jsonl', '.toml', '.yaml', '.yml',
    '.ini', '.cfg', '.ps1', '.sh', '.cmd', '.bat', '.tex', '.rst', '.svg', '.xml',
}
WINDOWS_PATH = re.compile(r'(?<![\w:])([a-z]:)([/\\]+)([\w. -]+)', re.IGNORECASE)
UNC_PATH = re.compile(r'(?<!\\)\\{2,}[\w.-]{2,}\\+[\w.$-]{2,}')
POSIX_PATH = re.compile(
    r'(?<![\w./:@])/(?:home|Users|root|mnt|media|workspace|workspaces|srv|tmp|var)/'
)
EMAIL = re.compile(r'(?<![\w./])[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}', re.IGNORECASE)
TOKEN = re.compile(
    r'\b(?:sk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{16,}|'
    r'gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{22,}|'
    r'AKIA[A-Z0-9]{16}|hf_[A-Za-z0-9]{20,}|AIza[A-Za-z0-9_-]{30,}|'
    r'xox[baprs]-[A-Za-z0-9-]{20,})\b'
)
SECRET_ASSIGNMENT = re.compile(
    r"""(?i)\b(?:api[_-]?key|access[_-]?token|auth[_-]?token|client[_-]?secret|password)"""
    r"""['"]?\s*[:=]\s*['"][^\s'"]{8,}['"]"""
)
PRIVATE_KEY = re.compile(r'-----BEGIN (?:[A-Z0-9]+ )?PRIVATE KEY-----')
CREDENTIAL_URL = re.compile(r'https?://[^/@\s]+:[^/@\s]+@')
LOCAL_LINK = re.compile(r'!?\[[^\]\r\n]*\]\((<[^>\r\n]+>|[^)\s]+)(?:\s+[^)\r\n]+)?\)')


@dataclass(frozen=True)
class Entry:
    path: Path
    depth: int
    directory: bool
    size: int
    link: bool


def inventory(root: Path) -> list[Entry]:
    entries: list[Entry] = []

    def visit(folder: Path, depth: int) -> None:
        with os.scandir(folder) as found:
            items = sorted(found, key=lambda item: (item.name.casefold(), item.name))
        for item in items:
            path = Path(item.path)
            info = item.stat(follow_symlinks=False)
            reparse = getattr(info, 'st_file_attributes', 0) & getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0)
            link = stat.S_ISLNK(info.st_mode) or bool(reparse)
            directory = stat.S_ISDIR(info.st_mode)
            entries.append(Entry(path, depth, directory, info.st_size if not (directory or link) else 0, link))
            if directory and not link:
                visit(path, depth + 1)

    visit(root, 1)
    return entries


def read_text(path: Path) -> str:
    data = path.read_bytes()
    if data.startswith((b'\xff\xfe', b'\xfe\xff')):
        return data.decode('utf-16')
    return data.decode('utf-8-sig')


def scan_text(entry: Entry, root: Path) -> tuple[list[str], list[str]]:
    relative = entry.path.relative_to(root).as_posix()
    try:
        text = read_text(entry.path)
    except (OSError, UnicodeError):
        return [f'{relative} · 文本读取或解码失败'], []
    errors: list[str] = []
    advisories: list[str] = []
    for i, line in enumerate(text.splitlines(), 1):
        location = f'{relative}:{i}'
        for match in WINDOWS_PATH.finditer(line):
            drive, _, component = match.groups()
            if drive.casefold() == 'c:' and component.casefold().strip() == 'windows':
                advisories.append(f'{location} · Windows 系统目录默认值')
            else:
                errors.append(f'{location} · Windows 绝对路径')
        if UNC_PATH.search(line):
            errors.append(f'{location} · Windows 网络共享绝对路径')
        # A leading slash in the root ignore file is Git's root-relative syntax.
        if entry.path.name != '.gitignore' and POSIX_PATH.search(line):
            errors.append(f'{location} · POSIX 绝对路径')
        if EMAIL.search(line):
            errors.append(f'{location} · 邮箱模式')
        if any(pattern.search(line) for pattern in
               (TOKEN, SECRET_ASSIGNMENT, PRIVATE_KEY, CREDENTIAL_URL)):
            errors.append(f'{location} · 疑似凭据模式')
    if entry.path == root / 'README.md':
        errors.extend(check_readme_links(text, root))
    return list(dict.fromkeys(errors)), list(dict.fromkeys(advisories))


def check_readme_links(text: str, root: Path) -> list[str]:
    findings = []
    fenced = False
    for i, line in enumerate(text.splitlines(), 1):
        if line.lstrip().startswith(('~~~', chr(96) * 3)):
            fenced = not fenced
        if fenced:
            continue
        for raw in LOCAL_LINK.findall(line):
            raw = raw.strip('<>')
            if raw.startswith(('#', 'https://', 'http://')):
                continue
            if raw.startswith(('/', '\\')) or re.match(r'^[A-Za-z]:', raw):
                findings.append(f'README.md:{i} · 文件链接必须使用仓库相对路径')
                continue
            try:
                parsed = urlsplit(raw)
                if parsed.scheme or parsed.netloc:
                    findings.append(f'README.md:{i} · 文件链接必须使用仓库相对路径')
                    continue
                target = (root / unquote(parsed.path)).resolve()
                if not target.is_relative_to(root) or not target.exists():
                    findings.append(f'README.md:{i} · 目标不存在或越过仓库边界')
            except ValueError:
                findings.append(f'README.md:{i} · 无法解析文件链接')
    return list(dict.fromkeys(findings))


def section(title: str, lines: list[str]) -> None:
    print(f'\n{title}')
    for line in lines or ['  无']:
        print(line)


def main() -> int:
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, nargs='?', default=Path(__file__).absolute().parents[1])
    location = parser.parse_args().root
    if not location.is_dir() or location.is_symlink() or (
            getattr(location.lstat(), 'st_file_attributes', 0)
            & getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0)):
        parser.error('root must be an existing ordinary directory')
    root = location.resolve()
    entries = inventory(root)
    if not (root / 'README.md').is_file():
        parser.error('root must contain README.md')
    red_lines: list[str] = []
    text_errors: list[str] = []
    advisories: list[str] = []
    large: list[str] = []
    needs_review: list[str] = []
    own_file = Path(__file__).resolve()
    root_scan_dirs = {'scripts', 'results', 'docs'}

    print(f'{root.name}/')
    for entry in entries:
        name = entry.path.name
        relative = entry.path.relative_to(root).as_posix()
        indent = '  ' * entry.depth
        suffix = entry.path.suffix.casefold()
        lowered = name.casefold()
        if entry.link:
            print(f'{indent}{name} [链接，未展开]')
            red_lines.append(f'{relative} · 符号链接或重解析点')
            continue
        if entry.directory:
            print(f'{indent}{name}/')
            if lowered in FORBIDDEN_DIRECTORIES:
                red_lines.append(f'{relative}/ · 禁入目录')
            continue

        print(f'{indent}{name}  ({entry.size:,} bytes)')
        if suffix in FORBIDDEN_SUFFIXES:
            red_lines.append(f'{relative} · 禁入文件扩展名 {suffix}')
        if lowered in SECRET_FILENAMES or lowered == '.env' or lowered.startswith('.env.'):
            red_lines.append(f'{relative} · 疑似凭据文件名')
        if entry.size > 1_000_000:
            large.append(f'{relative} · {entry.size:,} bytes ({entry.size / 1_000_000:.2f} MB)')
        if entry.size > 5_000_000:
            needs_review.append(f'[红线 > 5 MB] {relative} · {entry.size:,} bytes')
        parts = entry.path.relative_to(root).parts
        in_scan = len(parts) == 1 and name in {'README.md', '.gitignore', 'requirements.txt'}
        in_scan |= parts[0] in root_scan_dirs and suffix in TEXT_SUFFIXES
        if in_scan and entry.path != own_file:
            errors, hints = scan_text(entry, root)
            text_errors.extend(errors)
            advisories.extend(hints)

    files = [entry for entry in entries if not (entry.directory or entry.link)]
    size = sum(entry.size for entry in files)
    print(f'\n总计 {len(files)} 个文件，{size:,} bytes ({size / 1_000_000:.3f} MB，1 MB = 1,000,000 bytes)。')
    section(f'禁入文件、目录或链接（{len(red_lines)}）', red_lines)
    section('超过 1 MB 的文件', large)
    section('超过 5 MB、待复核的文件', needs_review)
    section(f'私有路径、邮箱、疑似凭据或无效链接（{len(text_errors)}）', text_errors)
    section('系统路径默认值，仅列位置', advisories)
    print('\n隐私模式仅回显文件、行号和类别。文本扫描覆盖 README、依赖清单、忽略规则、代码、结果和文档，'
          '跳过审计脚本自身的匹配定义与 PDF 等二进制内容。')
    failed = bool(red_lines or text_errors or needs_review)
    print('审计未通过。' if failed else '静态审计通过。')
    return int(failed)


if __name__ == '__main__':
    raise SystemExit(main())
