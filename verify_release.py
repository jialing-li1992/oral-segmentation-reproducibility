"""在 Python 3.12 标准库环境核对附件目录，并调用原有汇总复算程序。"""
from pathlib import Path
import hashlib
import json
import subprocess
import sys

BASE = Path(__file__).resolve().parent
PACKAGE = BASE / 'reproduction'
MANIFEST = PACKAGE / 'SHA256SUMS.txt'
EXPECTED = 'a18f86b9a8fd065e3189bb1a391e43de61bd8ca72cd7ce34753ccf5a334a9fcd'


def require(value, reason):
    if not value:
        raise ValueError(reason)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_files():
    require(not PACKAGE.is_symlink() and not MANIFEST.is_symlink(), 'Linked package or manifest')
    require(digest(MANIFEST) == EXPECTED, 'Unexpected Additional file 4 inventory')
    expected = {'SHA256SUMS.txt': EXPECTED}
    for line in MANIFEST.read_text(encoding='utf-8').splitlines():
        sha, name = line.split('  ', 1)
        require(name not in expected, 'Duplicate file entry')
        expected[name] = sha
    seen = set()
    for file in PACKAGE.rglob('*'):
        require(not file.is_symlink(), 'Symlink in reproduction directory')
        if file.is_dir():
            continue
        name = file.relative_to(PACKAGE).as_posix()
        require(name in expected and file.is_file(), 'Unexpected file in reproduction directory')
        require(digest(file) == expected[name], f'File differs from Additional file 4: {name}')
        seen.add(name)
    require(len(expected) == 298 and seen == set(expected), 'Missing package file')
    return len(seen)


def replay(script, expected):
    # 禁用用户环境与第三方依赖，脚本只读取已通过校验的汇总表。
    proc = subprocess.run([sys.executable, '-I', '-S', '-B', script], cwd=PACKAGE,
                          check=True, text=True, capture_output=True)
    result = json.loads(proc.stdout)
    require(result.get('status') == 'PASS' and all(result.get(k) == v for k, v in expected.items()),
            f'Unexpected aggregate report: {script}')
    return result


def main():
    count = verify_files()
    init = replay('pretraining/replay.py', {'numeric_checks': 2388, 'registered_fits': 24, 'evaluations': 96})
    source = replay('extensions/source/check_source.py', {'arithmetic_checks': 200, 'fits': 15, 'aggregate_rows': 80})
    print(json.dumps({'status': 'PASS', 'verified_files': count, 'initialization': init,
                      'source_sensitivity': source}, indent=2))


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        sys.exit(f'FAIL: {exc}')
