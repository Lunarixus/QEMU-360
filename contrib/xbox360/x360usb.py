#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-2.0-or-later
"""USB flash drive images for the emulated Xbox 360.

  x360usb.py create <img> [--size 8G] [--label XBOX360]
      Blank USB flash drive: MBR + one FAT32 partition, sparse file.
      Plug it in with "-drive if=none,id=x360usb,file=<img>,format=raw",
      then configure it in the dashboard (Settings > System > Storage >
      USB > Configure Now).

  x360usb.py ls <img> [path]
      List a directory of the FAT32 partition (e.g. Xbox360).

  x360usb.py xls <img> [path]
      List the Xbox 360 content partition (FATX in Xbox360\\Data0001+).

  x360usb.py fat-add <img> <file or folder>... [--to /DIR]
      Copy files (or a folder's contents) onto the stick's FAT32 side
      (DashLaunch's Usb:\\), long file names included.

  x360usb.py rgh <img> [--xexmenu <STFS package>] [--dashlaunch <xex>]
                [--ini <launch.ini>]
      On a stick the console has configured: put the package (XeXMenu) in
      Content\\0000000000000000\\<title id>\\<type>\\, DashLaunch's
      installer in \\DashLaunch\\ (content partition) and \\DASHLNCH\\
      (FAT32 root), and launch.ini in \\DashLaunch\\.
"""
import argparse
import os
import struct
import sys
import time

SECTOR = 512
PART_LBA = 2048


def parse_size(s):
    m = {'K': 1 << 10, 'M': 1 << 20, 'G': 1 << 30}
    s = s.upper().rstrip('B').rstrip('I')
    return int(float(s[:-1]) * m[s[-1]]) if s[-1] in m else int(s)


def fat_date_time(t=None):
    t = time.localtime(t)
    d = ((t.tm_year - 1980) << 9) | (t.tm_mon << 5) | t.tm_mday
    tm = (t.tm_hour << 11) | (t.tm_min << 5) | (t.tm_sec // 2)
    return d, tm


# ---------------------------------------------------------------- FAT32

class Fat32:
    """Minimal FAT32 access to the first MBR partition of a raw image."""

    def __init__(self, path, write=False):
        self.f = open(path, 'r+b' if write else 'rb')
        mbr = self.read(0, SECTOR)
        if mbr[510:512] != b'\x55\xaa':
            raise SystemExit('%s: no MBR' % path)
        self.part = struct.unpack_from('<I', mbr, 446 + 8)[0] * SECTOR
        bs = self.read(self.part, SECTOR)
        (self.bps, self.spc, self.rsvd, self.nfats) = struct.unpack_from(
            '<HBHB', bs, 11)
        self.fatsz = struct.unpack_from('<I', bs, 36)[0]
        self.root = struct.unpack_from('<I', bs, 44)[0]
        if bs[82:87] != b'FAT32':
            raise SystemExit('%s: partition is not FAT32' % path)
        self.fat_off = self.part + self.rsvd * self.bps
        self.data_off = self.fat_off + self.nfats * self.fatsz * self.bps
        self.csize = self.spc * self.bps

    def read(self, off, n):
        self.f.seek(off)
        return self.f.read(n)

    def fat(self, c):
        return struct.unpack('<I', self.read(self.fat_off + 4 * c, 4))[0] \
            & 0x0FFFFFFF

    def chain(self, c):
        out = []
        while 2 <= c < 0x0FFFFFF8:
            out.append(c)
            c = self.fat(c)
        return out

    def coff(self, c):
        return self.data_off + (c - 2) * self.csize

    def dir_entries(self, c):
        data = b''.join(self.read(self.coff(x), self.csize)
                        for x in self.chain(c))
        lfn = []
        for i in range(0, len(data), 32):
            e = data[i:i + 32]
            if e[0] == 0:
                break
            if e[0] == 0xE5:
                lfn = []
                continue
            if e[11] == 0x0F:
                lfn.insert(0, e[1:11] + e[14:26] + e[28:32])
                continue
            if e[11] & 0x08:
                lfn = []
                continue
            if lfn:
                name = b''.join(lfn).decode('utf-16-le').split('\0')[0]
            else:
                base = e[0:8].decode('latin-1').rstrip()
                ext = e[8:11].decode('latin-1').rstrip()
                name = base + ('.' + ext if ext else '')
            lfn = []
            clus = (struct.unpack_from('<H', e, 20)[0] << 16) | \
                struct.unpack_from('<H', e, 26)[0]
            size = struct.unpack_from('<I', e, 28)[0]
            yield name, e[11], clus, size

    def lookup(self, path):
        c, attr, size = self.root, 0x10, 0
        for part in [p for p in path.replace('\\', '/').split('/') if p]:
            for name, a, cl, sz in self.dir_entries(c):
                if name.lower() == part.lower():
                    c, attr, size = cl, a, sz
                    break
            else:
                return None
        return c, attr, size

    def extents(self, c, size):
        """[(image offset, length)] of a file's data, merged if contiguous."""
        out = []
        for x in self.chain(c):
            o = self.coff(x)
            if out and out[-1][0] + out[-1][1] == o:
                out[-1] = (out[-1][0], out[-1][1] + self.csize)
            else:
                out.append((o, self.csize))
        res, left = [], size
        for o, n in out:
            if left <= 0:
                break
            res.append((o, min(n, left)))
            left -= n
        return res


    # --- writing (contiguous allocation; enough for adding a few files) ---

    def _fat_set(self, c, v):
        for i in range(self.nfats):
            self.f.seek(self.fat_off + i * self.fatsz * self.bps + 4 * c)
            self.f.write(struct.pack('<I', v))

    def _alloc(self, n):
        """n contiguous free clusters, chained; returns the first."""
        total = (self.fatsz * self.bps) // 4
        fat = self.read(self.fat_off, total * 4)
        run = 0
        for c in range(2, total):
            if struct.unpack_from('<I', fat, 4 * c)[0] & 0x0FFFFFFF == 0:
                run += 1
                if run == n:
                    first = c - n + 1
                    for k in range(first, c):
                        self._fat_set(k, k + 1)
                    self._fat_set(c, 0x0FFFFFFF)
                    # FSInfo free count/next free: unknown
                    for b in (1, 7):
                        self.f.seek(self.part + b * self.bps + 488)
                        self.f.write(struct.pack('<II', 0xFFFFFFFF,
                                                 0xFFFFFFFF))
                    return first
            else:
                run = 0
        raise SystemExit('FAT32: no %d contiguous free clusters' % n)

    _OK83 = set('ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789$%\'-_@~`!(){}^#&')

    @classmethod
    def _is83(cls, name):
        if name.count('.') > 1 or name.startswith('.'):
            return False
        base, _, ext = name.upper().partition('.')
        return (0 < len(base) <= 8 and len(ext) <= 3 and
                all(ch in cls._OK83 for ch in base + ext))

    def _short(self, name, dirc):
        """8.3 name: the name itself if it fits, else BASE~N.EXT."""
        if self._is83(name):
            base, _, ext = name.upper().partition('.')
        else:
            stem, _, ext = name.upper().rpartition('.') if '.' in name \
                else (name.upper(), '', '')
            stem = ''.join(ch for ch in stem if ch in self._OK83) or 'FILE'
            ext = ''.join(ch for ch in ext if ch in self._OK83)[:3]
            taken = {n.upper() for n, *_ in self.dir_entries(dirc)}
            taken |= {e for e in self._raw_short_names(dirc)}
            for k in range(1, 1000):
                tail = '~%d' % k
                base = stem[:8 - len(tail)] + tail
                if (base + ('.' + ext if ext else '')) not in taken:
                    break
        return base.ljust(8).encode('ascii') + ext.ljust(3).encode('ascii')

    def _raw_short_names(self, dirc):
        data = b''.join(self.read(self.coff(x), self.csize)
                        for x in self.chain(dirc))
        for i in range(0, len(data), 32):
            e = data[i:i + 32]
            if e[0] == 0:
                break
            if e[0] != 0xE5 and e[11] != 0x0F:
                base = e[0:8].decode('latin-1').rstrip()
                ext = e[8:11].decode('latin-1').rstrip()
                yield base + ('.' + ext if ext else '')

    def _add_entry(self, dirc, name, attr, clus, size):
        d, t = fat_date_time()
        short = self._short(name, dirc)
        ents = []
        if not self._is83(name) or name != name.upper():
            # long file name entries (VFAT), last part first
            csum = 0
            for b in short:
                csum = (((csum & 1) << 7) + (csum >> 1) + b) & 0xff
            u = name.encode('utf-16-le')
            chunks = [u[i:i + 26] for i in range(0, len(u), 26)]
            if len(chunks[-1]) < 26:
                chunks[-1] += b'\0\0'
                chunks[-1] = chunks[-1].ljust(26, b'\xff')
            for n in range(len(chunks), 0, -1):
                c = chunks[n - 1]
                seq = n | (0x40 if n == len(chunks) else 0)
                ents.append(struct.pack('<B10sBBB12sH4s', seq, c[0:10], 0x0F,
                                        0, csum, c[10:22], 0, c[22:26]))
        ents.append(struct.pack('<11sBBBHHHHHHHI', short, attr, 0, 0, t, d, d,
                                clus >> 16, t, d, clus & 0xffff, size))
        need = len(ents)
        for x in self.chain(dirc):
            o = self.coff(x)
            data = self.read(o, self.csize)
            run = 0
            for i in range(0, self.csize, 32):
                run = run + 1 if data[i] in (0x00, 0xE5) else 0
                if run == need:
                    self.f.seek(o + i - 32 * (need - 1))
                    self.f.write(b''.join(ents))
                    return
        # no room: grow the directory by a zeroed cluster
        nc = self._alloc(1)
        self.f.seek(self.coff(nc))
        self.f.write(bytes(self.csize))
        self._fat_set(self.chain(dirc)[-1], nc)
        self.f.seek(self.coff(nc))
        self.f.write(b''.join(ents))

    def mkdir(self, path):
        c = self.root
        for part in [p for p in path.split('/') if p]:
            for name, a, cl, sz in self.dir_entries(c):
                if name.lower() == part.lower() and a & 0x10:
                    c = cl
                    break
            else:
                nc = self._alloc(1)
                d, t = fat_date_time()
                blk = bytearray(self.csize)
                dot = struct.pack('<11sBBBHHHHHHHI', b'.          ', 0x10,
                                  0, 0, t, d, d, nc >> 16, t, d, nc & 0xffff,
                                  0)
                pc = 0 if c == self.root else c
                dd = struct.pack('<11sBBBHHHHHHHI', b'..         ', 0x10,
                                 0, 0, t, d, d, pc >> 16, t, d, pc & 0xffff,
                                 0)
                blk[0:32], blk[32:64] = dot, dd
                self.f.seek(self.coff(nc))
                self.f.write(blk)
                self._add_entry(c, part, 0x10, nc, 0)
                c = nc
        return c

    def add_file(self, src, path):
        parts = [p for p in path.split('/') if p]
        dirc = self.mkdir('/'.join(parts[:-1]))
        if any(n.lower() == parts[-1].lower()
               for n, *_ in self.dir_entries(dirc)):
            print('FAT32: %s already there, skipped' % path)
            return
        size = os.path.getsize(src)
        n = max(1, -(-size // self.csize))
        first = self._alloc(n)
        with open(src, 'rb') as s:
            self.f.seek(self.coff(first))
            while True:
                b = s.read(1 << 20)
                if not b:
                    break
                self.f.write(b)
        self._add_entry(dirc, parts[-1], 0x20, first, size)
        print('FAT32: added %s (%d bytes)' % (path, size))


# ----------------------------------------------------------------- FATX

class XboxStorage:
    """
    The content partition of a USB stick configured by the console
    (Xbox360\\Data*, as written by dashboard 17559):
      Data0000  512 MiB: config block, system cache/extended partitions
      Data0001+ the content partition, cut into files (Data0002 onward
                1 GiB each) and seen by the kernel as one volume:
                  0x0000  FATX header ("XTAF", big-endian: id, sectors per
                          cluster, root cluster)
                  0x1000  the FAT: round_up((size / cluster + 1) * entry,
                          4 KiB) bytes, 32-bit entries when that is 0xFFF0
                          clusters or more, else 16-bit (it runs past the
                          end of Data0001 into Data0002)
                  then    clusters 1, 2, ... (cluster 1 = root directory)
    Directory entries are 64 bytes: name length (0x00/0xFF = end, 0xE5 =
    deleted), attributes, 42-byte name, first cluster, size, then created/
    written/accessed timestamps (FAT date << 16 | time), all big-endian.
    """

    def __init__(self, fs):
        self.fs = fs
        self.files = []                 # [(extents, size)] of Data0001+
        i = 1
        while True:
            r = fs.lookup('Xbox360/Data%04d' % i)
            if not r:
                break
            self.files.append((fs.extents(r[0], r[2]), r[2]))
            i += 1
        if len(self.files) < 2:
            raise SystemExit('no Xbox360\\Data0001/Data0002: configure the '
                             'stick in the dashboard first (Settings > '
                             'System > Storage > Y > Configure Now)')
        hdr = self._data_rw(0, 16)
        magic, self.vid, spc, self.root = struct.unpack('>4sIII', hdr)
        if magic != b'XTAF':
            raise SystemExit('Data0001: no XTAF header')
        self.csize = spc * SECTOR
        size = sum(s for _, s in self.files)
        maxc = size // self.csize + 1
        self.esz = 2 if maxc < 0xFFF0 else 4
        fat_size = -(-(maxc * self.esz) // 0x1000) * 0x1000
        self.data_start = 0x1000 + fat_size
        self.nclus = (size - self.data_start) // self.csize
        self.fat = bytearray(self._data_rw(0x1000, fat_size))
        self.eoc = 0xFFFFFFFF if self.esz == 4 else 0xFFFF

    # raw access through FAT32 extents
    def _map(self, exts, off, n):
        out = []
        for o, l in exts:
            if off >= l:
                off -= l
                continue
            k = min(n, l - off)
            out.append((o + off, k))
            n -= k
            off = 0
            if not n:
                break
        if n:
            raise SystemExit('FATX: access past the end of a Data file')
        return out

    def _rd(self, exts, off, n):
        return b''.join(self.fs.read(o, k) for o, k in self._map(exts, off, n))

    def _wr(self, exts, off, data):
        p = 0
        for o, k in self._map(exts, off, len(data)):
            self.fs.f.seek(o)
            self.fs.f.write(data[p:p + k])
            p += k

    def _data_rw(self, off, n=None, data=None):
        """Read n bytes / write data at a partition byte offset."""
        n = len(data) if data is not None else n
        out, p = [], 0
        for exts, size in self.files:
            if off >= size:
                off -= size
                continue
            k = min(n - p, size - off)
            if data is not None:
                self._wr(exts, off, data[p:p + k])
            else:
                out.append(self._rd(exts, off, k))
            p += k
            off = 0
            if p == n:
                break
        if p != n:
            raise SystemExit('FATX: access past the end of the partition')
        return b''.join(out)

    def _coff(self, c):
        return self.data_start + (c - 1) * self.csize

    def _get(self, c):
        if self.esz == 4:
            return struct.unpack_from('>I', self.fat, 4 * c)[0]
        return struct.unpack_from('>H', self.fat, 2 * c)[0]

    def _set(self, c, v):
        if self.esz == 4:
            struct.pack_into('>I', self.fat, 4 * c, v & 0xFFFFFFFF)
        else:
            struct.pack_into('>H', self.fat, 2 * c, v & 0xFFFF)

    def chain(self, c):
        out = []
        while 1 <= c <= self.nclus and len(out) <= self.nclus:
            out.append(c)
            c = self._get(c)
        return out

    def alloc(self, n):
        """n clusters (contiguous when possible), chained."""
        got, c = [], 1
        while len(got) < n:
            c += 1
            if c > self.nclus:
                raise SystemExit('FATX: content partition full')
            if self._get(c) == 0:
                got.append(c)
        for a, b in zip(got, got[1:]):
            self._set(a, b)
        self._set(got[-1], self.eoc)
        return got

    def entries(self, dirc):
        for c in self.chain(dirc):
            blk = self._data_rw(self._coff(c), self.csize)
            for i in range(0, self.csize, 64):
                e = blk[i:i + 64]
                if e[0] in (0x00, 0xFF):
                    return
                if e[0] == 0xE5 or e[0] > 42:
                    continue
                name = e[2:2 + e[0]].decode('latin-1')
                fc, size = struct.unpack_from('>II', e, 0x2C)
                yield name, e[1], fc, size

    @staticmethod
    def _stamp():
        d, t = fat_date_time()
        return (d << 16) | t

    def _add_entry(self, dirc, name, attr, fc, size):
        if len(name) > 42:
            raise SystemExit('FATX: name longer than 42: %s' % name)
        ts = self._stamp()
        ent = struct.pack('>BB42sIIIII', len(name), attr,
                          name.encode('latin-1').ljust(42, b'\xff'), fc, size,
                          ts, ts, ts)
        chain = self.chain(dirc)
        for c in chain:
            blk = self._data_rw(self._coff(c), self.csize)
            for i in range(0, self.csize, 64):
                if blk[i] in (0x00, 0xFF, 0xE5):
                    self._data_rw(self._coff(c) + i, data=ent)
                    return
        nc = self.alloc(1)[0]                   # grow the directory
        self._set(chain[-1], nc)
        self._data_rw(self._coff(nc), data=ent + b'\xff' * (self.csize - 64))

    def mkdir(self, path):
        c = self.root
        for part in [p for p in path.replace('\\', '/').split('/') if p]:
            for name, a, fc, sz in self.entries(c):
                if name.lower() == part.lower() and a & 0x10:
                    c = fc
                    break
            else:
                nc = self.alloc(1)[0]
                self._data_rw(self._coff(nc), data=b'\xff' * self.csize)
                self._add_entry(c, part, 0x10, nc, 0)
                c = nc
        return c

    def add_file(self, src, path):
        parts = [p for p in path.replace('\\', '/').split('/') if p]
        dirc = self.mkdir('/'.join(parts[:-1]))
        for name, a, fc, sz in self.entries(dirc):
            if name.lower() == parts[-1].lower():
                print('FATX: %s already there, skipped' % path)
                return
        size = os.path.getsize(src)
        clus = self.alloc(max(1, -(-size // self.csize)))
        with open(src, 'rb') as s:
            i = 0
            while i < len(clus):
                # write runs of consecutive clusters in one go
                j = i
                while j + 1 < len(clus) and clus[j + 1] == clus[j] + 1:
                    j += 1
                b = s.read((j - i + 1) * self.csize)
                if b:
                    self._data_rw(self._coff(clus[i]), data=b)
                i = j + 1
        self._add_entry(dirc, parts[-1], 0, clus[0], size)
        print('FATX: added %s (%d bytes)' % (path, size))

    def flush(self):
        self._data_rw(0x1000, data=bytes(self.fat))

    def ls(self, path, depth=0, maxdepth=8):
        c = self.root
        for part in [p for p in path.replace('\\', '/').split('/') if p]:
            for name, a, fc, sz in self.entries(c):
                if name.lower() == part.lower():
                    c = fc
                    break
            else:
                raise SystemExit('FATX: %s not found' % path)
        for name, a, fc, sz in self.entries(c):
            print('%s%s %12d  %s' % ('  ' * depth, 'd' if a & 0x10 else '-',
                                     sz, name))
            if a & 0x10 and depth < maxdepth:
                self.ls(path + '/' + name, depth + 1, maxdepth)


def rgh_setup(img, xexmenu, dashlaunch, dashlaunch_ini):
    """XeXMenu into the content partition; DashLaunch's installer on both
    the FAT32 root and the content partition so XeXMenu can browse to it."""
    fs = Fat32(img, write=True)
    st = XboxStorage(fs)
    if xexmenu:
        name = os.path.basename(xexmenu)
        with open(xexmenu, 'rb') as f:
            h = f.read(0x364)
        if h[:4] not in (b'CON ', b'LIVE', b'PIRS'):
            raise SystemExit('%s: not an STFS package' % xexmenu)
        ctype, tid = struct.unpack_from('>I', h, 0x344)[0], \
            struct.unpack_from('>I', h, 0x360)[0]
        st.add_file(xexmenu, 'Content/0000000000000000/%08X/%08X/%s' %
                    (tid, ctype, name))
    if dashlaunch:
        st.add_file(dashlaunch, 'DashLaunch/default.xex')
        fs.add_file(dashlaunch, 'DASHLNCH/DEFAULT.XEX')
    if dashlaunch_ini:
        st.add_file(dashlaunch_ini, 'DashLaunch/launch.ini')
    st.flush()
    fs.f.flush()


def create(path, size, label):
    if os.path.exists(path):
        raise SystemExit('%s exists (delete it first)' % path)
    total = size // SECTOR
    psecs = total - PART_LBA
    spc = 64 if size > (16 << 30) else 32 if size > (8 << 30) else 16 \
        if size > (2 << 30) else 8
    rsvd, nfats = 32, 2
    fatsz = 1
    while True:
        clusters = (psecs - rsvd - nfats * fatsz) // spc
        need = ((clusters + 2) * 4 + SECTOR - 1) // SECTOR
        if need <= fatsz:
            break
        fatsz = need
    with open(path, 'wb') as f:
        f.truncate(size)
        # MBR: one FAT32 LBA partition
        mbr = bytearray(SECTOR)
        struct.pack_into('<I', mbr, 440, int(time.time()) & 0xffffffff)
        pe = struct.pack('<B3sB3sII', 0x00, b'\xfe\xff\xff', 0x0C,
                         b'\xfe\xff\xff', PART_LBA, psecs)
        mbr[446:462] = pe
        mbr[510:512] = b'\x55\xaa'
        f.seek(0)
        f.write(mbr)
        # boot sector
        bs = bytearray(SECTOR)
        bs[0:3] = b'\xeb\x58\x90'
        bs[3:11] = b'MSWIN4.1'
        struct.pack_into('<HBHBHHBHHHII', bs, 11, SECTOR, spc, rsvd, nfats,
                         0, 0, 0xF8, 0, 63, 255, PART_LBA, psecs)
        struct.pack_into('<IHHIHH', bs, 36, fatsz, 0, 0, 2, 1, 6)
        lab = label.upper().encode('ascii')[:11].ljust(11)
        struct.pack_into('<BBBI11s8s', bs, 64, 0x80, 0, 0x29,
                         int(time.time() * 7) & 0xffffffff, lab, b'FAT32   ')
        bs[510:512] = b'\x55\xaa'
        fsi = bytearray(SECTOR)
        struct.pack_into('<I', fsi, 0, 0x41615252)
        struct.pack_into('<III', fsi, 484, 0x61417272, clusters - 1, 3)
        struct.pack_into('<I', fsi, 508, 0xAA550000)
        base = PART_LBA * SECTOR
        for b in (0, 6):
            f.seek(base + b * SECTOR)
            f.write(bs)
            f.write(fsi)
        # FATs: media, EOC, root dir (cluster 2)
        fat0 = struct.pack('<III', 0x0FFFFFF8, 0x0FFFFFFF, 0x0FFFFFFF)
        for i in range(nfats):
            f.seek(base + (rsvd + i * fatsz) * SECTOR)
            f.write(fat0)
        # root directory: volume label
        d, t = fat_date_time()
        ent = struct.pack('<11sBBBHHHHHHHI', lab, 0x08, 0, 0, t, d, d, 0,
                          t, d, 0, 0)
        f.seek(base + (rsvd + nfats * fatsz) * SECTOR)
        f.write(ent)
    print('%s: %d MiB, FAT32 "%s", %d clusters of %d KiB' %
          (path, size >> 20, label, clusters, spc * SECTOR >> 10))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('create')
    c.add_argument('img')
    c.add_argument('--size', default='8G')
    c.add_argument('--label', default='XBOX360')
    l = sub.add_parser('ls')
    l.add_argument('img')
    l.add_argument('path', nargs='?', default='/')
    x = sub.add_parser('xls')
    x.add_argument('img')
    x.add_argument('path', nargs='?', default='/')
    fa = sub.add_parser('fat-add')
    fa.add_argument('img')
    fa.add_argument('src', nargs='+')
    fa.add_argument('--to', default='/', help='FAT32 directory (default root)')
    r = sub.add_parser('rgh')
    r.add_argument('img')
    r.add_argument('--xexmenu')
    r.add_argument('--dashlaunch')
    r.add_argument('--ini')
    a = ap.parse_args()
    if a.cmd == 'create':
        create(a.img, parse_size(a.size), a.label)
    elif a.cmd == 'xls':
        XboxStorage(Fat32(a.img)).ls(a.path)
    elif a.cmd == 'fat-add':
        fs = Fat32(a.img, write=True)
        for src in a.src:
            files = [src] if os.path.isfile(src) else sorted(
                os.path.join(dp, f) for dp, _, fl in os.walk(src) for f in fl
                if not f.startswith('.'))
            base = src if os.path.isdir(src) else os.path.dirname(src)
            for f in files:
                rel = os.path.relpath(f, base)
                fs.add_file(f, a.to.rstrip('/') + '/' + rel)
        fs.f.flush()
    elif a.cmd == 'rgh':
        rgh_setup(a.img, a.xexmenu, a.dashlaunch, a.ini)
    elif a.cmd == 'ls':
        fs = Fat32(a.img)
        r = fs.lookup(a.path)
        if not r:
            raise SystemExit('%s: not found' % a.path)
        for name, attr, cl, sz in fs.dir_entries(r[0]):
            print('%s %12d  %s' % ('d' if attr & 0x10 else '-', sz, name))


if __name__ == '__main__':
    main()
