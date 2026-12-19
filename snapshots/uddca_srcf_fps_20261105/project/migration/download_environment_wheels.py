"""Download pip-resolved wheels with bounded ranges and verify pip's SHA256 hashes."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import time
from urllib.parse import unquote, urlsplit
import requests

M = Path('/root/autodl-tmp/underwater/yolo-ce/migration')
OUT = M / 'env_torch201_wheels'
OUT.mkdir(exist_ok=True)
resolved = json.loads((M / 'env_torch201_resolved.json').read_text())['install']

def download(item):
    info = item['download_info']
    url = info['url']
    expected = info['archive_info']['hashes']['sha256']
    path = OUT / unquote(Path(urlsplit(url).path).name)
    assert path.suffix == '.whl', path
    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == expected:
        return path.name
    header = requests.head(url, allow_redirects=True, timeout=30)
    header.raise_for_status()
    size = int(header.headers['Content-Length'])
    partial = path.with_suffix('.partial')
    fd = os.open(str(partial), os.O_CREAT | os.O_RDWR, 0o600)
    os.ftruncate(fd, size)
    chunk_size = max(1024 * 1024, (size + 7) // 8)
    def segment(start):
        end = min(start + chunk_size, size) - 1
        for attempt in range(4):
            offset = start
            try:
                with requests.get(url, headers={'Range': f'bytes={start}-{end}'}, stream=True, timeout=(20, 60)) as response:
                    response.raise_for_status()
                    if response.status_code == 200:
                        assert start == 0 and end == size - 1
                    else:
                        assert response.status_code == 206
                        assert response.headers['Content-Range'].startswith(f'bytes {start}-{end}/')
                    for block in response.iter_content(1024 * 1024):
                        assert offset + len(block) <= end + 1
                        written = 0
                        while written < len(block):
                            written += os.pwrite(fd, block[written:], offset + written)
                        offset += len(block)
                assert offset == end + 1
                return
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(attempt + 1)
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(segment, range(0, size, chunk_size)))
        os.fsync(fd)
    finally:
        os.close(fd)
    digest = hashlib.sha256()
    with partial.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    assert digest.hexdigest() == expected, ('SHA256 mismatch', path.name)
    partial.replace(path)
    print('WHEEL_VERIFIED', path.name, size, flush=True)
    return path.name

with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
    result = list(pool.map(download, resolved))
print('ALL_WHEELS_VERIFIED', len(result), flush=True)
