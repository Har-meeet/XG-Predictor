"""Fetch the frozen StatsBomb release or verify the existing data before reuse."""
import argparse
import hashlib
from pathlib import Path
import shutil
import tarfile
import tempfile
from urllib.request import urlopen

from prepare_shot_data import SOURCE_COMMIT

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / 'data' / f'statsbomb-open-data-{SOURCE_COMMIT[:7]}'
URL = f'https://codeload.github.com/hudl/open-data/tar.gz/{SOURCE_COMMIT}'
# SHA-256 over sorted "path Git-blob-ID\n" lines for data/**/*.json in the Git tree.
TREE = 'd80684cb834392337a60a1bb35c1cfc9f11c33ade73214a26daec62d69a57094'


def verify(root):
    manifest = hashlib.sha256()
    paths = sorted((root/'data').rglob('*.json'), key=lambda p: p.as_posix())
    for path in paths:
        blob = hashlib.sha1(f'blob {path.stat().st_size}\0'.encode())
        with path.open('rb') as src:
            for block in iter(lambda: src.read(1024*1024), b''):
                blob.update(block)
        manifest.update(f'{path.relative_to(root).as_posix()} {blob.hexdigest()}\n'.encode())
    if manifest.hexdigest() != TREE:
        raise ValueError(f'Unexpected data in {root}. Expected the 8,977 JSON files at {SOURCE_COMMIT}. '
                         'Move an incomplete copy aside before retrying.')
    print(f'Verified {len(paths):,} JSON files at {SOURCE_COMMIT}', flush=True)


def install(archive=None):
    if TARGET.exists():
        verify(TARGET)
        return
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=TARGET.parent) as folder:
        staging = Path(folder)/'release'
        if archive is None:
            archive = Path(folder)/'snapshot.tar.gz'
            print(f'Downloading {URL}', flush=True)
            with urlopen(URL, timeout=120) as src, archive.open('xb') as dest:
                shutil.copyfileobj(src, dest, 1024*1024)
        with tarfile.open(archive, 'r|gz', bufsize=1024*1024) as tar:
            for item in tar:
                if not item.isfile():
                    continue
                key = item.name.removeprefix(f'open-data-{SOURCE_COMMIT}/')
                if key not in ('README.md','LICENSE.pdf') and not (
                    key.startswith('data/') and key.endswith('.json')):
                    continue
                if '..' in Path(key).parts or '\\' in key or ':' in key:
                    raise ValueError('Unsafe path in archive')
                path = staging/key
                path.parent.mkdir(parents=True,exist_ok=True)
                with tar.extractfile(item) as src, path.open('xb') as dest:
                    shutil.copyfileobj(src,dest,1024*1024)
        verify(staging)
        staging.rename(TARGET)
    print(f'Installed in {TARGET}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path,help='Existing GitHub tar.gz for the pinned commit')
    install(parser.parse_args().archive)
