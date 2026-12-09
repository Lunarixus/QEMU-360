#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
"""Xbox 360 hard disk image (raw, retail layout) tool.

  x360hdd.py ls   <hdd.img> [path]
  x360hdd.py iso  <hdd.img> <game.iso> <dir>   e.g. Games/MyGame
  x360hdd.py put  <hdd.img> <host dir> <dir>   copy a folder, e.g. Apps/MyApp

The data partition (Hdd:\\ in DashLaunch, \\Device\\Harddisk0\\Partition1)
starts at 0x130EB0000 and must have been formatted by the dashboard
(Settings > System > Storage). `iso` copies the game partition of an
Xbox 360 disc image (XDVDFS, XGD2/XGD1/XGD3 or plain) straight from the
ISO into <dir>, without a temporary copy. Files already there are skipped.
"""
import argparse, os, struct, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import x360usb as u

DATA_PART = 0x130EB0000


class HddData(u.XboxStorage):
    """The FATX code of x360usb.XboxStorage on a raw partition."""

    def __init__(self, path, write=False):
        self.f = open(path, 'r+b' if write else 'rb')
        size = os.path.getsize(path) - DATA_PART
        self.size = size
        hdr = self._data_rw(0, 16)
        magic, self.vid, spc, self.root = struct.unpack('>4sIII', hdr)
        if magic != b'XTAF':
            raise SystemExit('no FATX data partition at 0x%X: format the '
                             'drive in the dashboard first' % DATA_PART)
        self.csize = spc * u.SECTOR
        maxc = size // self.csize + 1
        self.esz = 2 if maxc < 0xFFF0 else 4
        fat_size = -(-(maxc * self.esz) // 0x1000) * 0x1000
        self.data_start = 0x1000 + fat_size
        self.nclus = (size - self.data_start) // self.csize
        self.fat = bytearray(self._data_rw(0x1000, fat_size))
        self.eoc = 0xFFFFFFFF if self.esz == 4 else 0xFFFF
        self.hint = 2

    def _data_rw(self, off, n=None, data=None):
        if off + (len(data) if data is not None else n) > self.size:
            raise SystemExit('FATX: access past the end of the partition')
        self.f.seek(DATA_PART + off)
        if data is not None:
            self.f.write(data)
            return None
        return self.f.read(n)

    def alloc(self, n):
        got, c = [], self.hint
        while len(got) < n:
            if c > self.nclus:
                if self.hint == 2:
                    raise SystemExit('FATX: data partition full')
                self.hint, c = 2, 2         # wrap once
                continue
            if self._get(c) == 0:
                got.append(c)
            c += 1
        self.hint = c
        for a, b in zip(got, got[1:]):
            self._set(a, b)
        self._set(got[-1], self.eoc)
        return got

    def add_stream(self, src, off, size, path):
        parts = [p for p in path.replace('\\', '/').split('/') if p]
        dirc = self.mkdir('/'.join(parts[:-1]))
        for name, a, fc, sz in self.entries(dirc):
            if name.lower() == parts[-1].lower():
                return False
        clus = self.alloc(max(1, -(-size // self.csize)))
        i, done = 0, 0
        while i < len(clus):
            j = i
            while j + 1 < len(clus) and clus[j + 1] == clus[j] + 1 \
                    and (j - i + 1) * self.csize < (64 << 20):
                j += 1
            n = min((j - i + 1) * self.csize, size - done)
            if n > 0:
                src.seek(off + done)
                self._data_rw(self._coff(clus[i]), data=src.read(n))
                done += n
            i = j + 1
        self._add_entry(dirc, parts[-1], 0, clus[0], size)
        return True

    def flush(self):
        self._data_rw(0x1000, data=bytes(self.fat))
        self.f.flush()


def xdvdfs_walk(f):
    for base in (0xFD90000, 0x18300000, 0x2080000, 0):
        f.seek(base + 32 * 2048)
        if f.read(20) == b'MICROSOFT*XBOX*MEDIA':
            break
    else:
        raise SystemExit('no XDVDFS game partition in the image')
    root, rsize = struct.unpack('<II', f.read(8))

    def walk(sector, size, prefix):
        f.seek(base + sector * 2048)
        d = f.read(size)
        out = []

        def tree(o):
            if o * 4 + 14 > len(d):
                return
            l, r, s, sz, attr, nl = struct.unpack_from('<HHIIBB', d, o * 4)
            if l == 0xFFFF and r == 0xFFFF:
                return
            if l:
                tree(l)
            out.append((d[o * 4 + 14:o * 4 + 14 + nl].decode('latin-1'),
                        s, sz, attr))
            if r:
                tree(r)
        if size:
            tree(0)
        for name, s, sz, attr in out:
            p = prefix + '/' + name if prefix else name
            if attr & 0x10:
                yield from walk(s, sz, p)
            else:
                yield p, base + s * 2048, sz
    yield from walk(root, rsize, '')


def put_dir(h, src, dest):
    """Copy host folder src (files and empty folders) to Hdd:\\dest."""
    files, dirs = [], []
    for root, dn, fn in os.walk(src):
        dn[:] = sorted(d for d in dn if not d.startswith('.'))
        rel = os.path.relpath(root, src)
        rel = '' if rel == '.' else rel
        for d in dn:
            dirs.append(os.path.join(rel, d))
        for f in sorted(fn):
            if f.startswith('.'):           # .DS_Store and the like
                continue
            files.append((os.path.join(rel, f), os.path.join(root, f)))
    for p in dirs + [f for f, _ in files]:
        if len(os.path.basename(p)) > 42:
            raise SystemExit('name longer than 42 (FATX limit): %s' % p)
    sizes = [os.path.getsize(f) for _, f in files]
    need = sum(max(1, -(-sz // h.csize)) for sz in sizes) * h.csize
    free = sum(1 for c in range(2, h.nclus + 1) if h._get(c) == 0) * h.csize
    print('%d files, %.1f MB needed, %.2f GB free' %
          (len(files), need / 1e6, free / 1e9))
    if need > free:
        raise SystemExit('not enough free space on the data partition')
    h.mkdir(dest)
    for d in dirs:
        h.mkdir(dest + '/' + d.replace(os.sep, '/'))
    skipped = 0
    for (rel, path), sz in zip(files, sizes):
        with open(path, 'rb') as f:
            target = dest + '/' + rel.replace(os.sep, '/')
            if not h.add_stream(f, 0, sz, target):
                skipped += 1
    h.flush()
    print('done: %d files into Hdd:\\%s%s' %
          (len(files) - skipped, dest.replace('/', '\\'),
           ' (%d already there, left alone)' % skipped if skipped else ''))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    p = sp.add_parser('ls')
    p.add_argument('img')
    p.add_argument('path', nargs='?', default='')
    p = sp.add_parser('iso')
    p.add_argument('img')
    p.add_argument('iso')
    p.add_argument('dir')
    p = sp.add_parser('put')
    p.add_argument('img')
    p.add_argument('src')
    p.add_argument('dir')
    a = ap.parse_args()
    if a.cmd == 'ls':
        HddData(a.img).ls(a.path, maxdepth=0 if a.path == '' else 1)
        return
    h = HddData(a.img, write=True)
    if a.cmd == 'put':
        return put_dir(h, a.src, a.dir)
    files = list(xdvdfs_walk(open(a.iso, 'rb')))
    for p, _, _ in files:
        if len(p.rsplit('/', 1)[-1]) > 42:
            raise SystemExit('name longer than 42 (FATX limit): %s' % p)
    need = sum(-(-sz // h.csize) for _, _, sz in files) * h.csize
    free = sum(1 for c in range(2, h.nclus + 1) if h._get(c) == 0) * h.csize
    print('%d files, %.2f GB needed, %.2f GB free' %
          (len(files), need / 1e9, free / 1e9))
    if need > free:
        raise SystemExit('not enough free space on the data partition')
    # The image is sparse: the copy also needs that much space on the host.
    # Running out mid-write would leave directory entries pointing at
    # clusters the on-disk FAT still calls free, so check before every
    # file, keep the FAT on disk current, and stop cleanly instead.
    margin = 1 << 30
    def host_free():
        st = os.statvfs(a.img)
        return st.f_bavail * st.f_frsize
    if host_free() < need + margin:
        raise SystemExit('only %.2f GB free on the host disk; the copy needs '
                         '%.2f GB plus 1 GB to spare' %
                         (host_free() / 1e9, need / 1e9))
    total, added, since = sum(sz for _, _, sz in files), 0, 0
    with open(a.iso, 'rb') as src:
        for i, (p, off, sz) in enumerate(files):
            if host_free() < sz + margin:
                h.flush()
                raise SystemExit('host disk nearly full: stopped before %s. '
                                 'The copied files are intact; free space and '
                                 'run the same command again to finish.' % p)
            h.add_stream(src, off, sz, a.dir + '/' + p)
            added += sz
            since += sz
            if since >= (256 << 20) or i % 50 == 0:
                print('  %5.1f%%  %s' % (100.0 * added / total, p), flush=True)
                h.flush()                   # keep the FAT consistent as we go
                since = 0
    h.flush()
    print('done: %d files into Hdd:\\%s' %
          (len(files), a.dir.replace('/', '\\')))


if __name__ == '__main__':
    main()
