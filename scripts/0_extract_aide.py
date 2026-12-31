"""Bước 0 (tuỳ chọn): lấy một phần bộ AIDE khi chưa tải đủ 10 phần AIDE_Dataset.zip.001 … .010.

Mười phần này là một file zip bị cắt theo byte. Mục lục và toàn bộ thư mục annotation/ (khung xương, nhãn) nằm trong phần .010,
nên chỉ cần phần đó (13,4 GB) để chạy các bước 1, 3, 4, 6. Ảnh bốn camera (bước 2) cần đủ 10 phần.

    python scripts/0_extract_aide.py <thư mục chứa các phần> <thư mục ra>                  # chỉ annotation/
    python scripts/0_extract_aide.py <thư mục chứa các phần> <thư mục ra> --match .jpg      # ảnh nằm trong các phần đã tải
"""
import argparse
import struct
import sys
import zlib
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")


class Parts:
    """Đọc các phần đã tải như một file liền mạch."""

    def __init__(self, folder):
        self.paths = {int(p.suffix[1:]): p for p in Path(folder).glob("*.zip.[0-9][0-9][0-9]")}
        if not self.paths:
            sys.exit(f"Không thấy file *.zip.NNN trong {folder}")
        self.n = max(self.paths)
        self.last_size = self.paths[self.n].stat().st_size
        self.cd_offset, self.cd_size = self._find_directory()

    def _find_directory(self):
        size = min(self.last_size, 1 << 20)
        with open(self.paths[self.n], "rb") as f:
            f.seek(self.last_size - size)
            tail = f.read()
        end = tail.rfind(b"PK\x05\x06")
        if end < 0:
            sys.exit(f"{self.paths[self.n].name} không phải phần cuối của file zip; cần có phần .010")
        cd_size, cd_offset = struct.unpack("<II", tail[end + 12:end + 20])
        if 0xFFFFFFFF in (cd_size, cd_offset):                              # zip64
            end = tail.rfind(b"PK\x06\x06", 0, end)
            cd_size, cd_offset = struct.unpack("<QQ", tail[end + 40:end + 56])
        start_of_last = cd_offset + cd_size - (self.last_size - size + end)  # vị trí của phần cuối trong toàn file zip
        self.part_size = start_of_last // (self.n - 1) if self.n > 1 else self.last_size
        if self.n > 1 and start_of_last % (self.n - 1):
            sys.exit("Các phần không cùng kích thước; kiểm lại file đã tải")
        return cd_offset, cd_size

    def part_of(self, offset):
        return min(offset // self.part_size + 1, self.n)

    def has(self, offset, size):
        return all(k in self.paths for k in range(self.part_of(offset), self.part_of(offset + size - 1) + 1))

    def read(self, offset, size):
        out = b""
        while size:
            k = self.part_of(offset)
            local = offset - (k - 1) * self.part_size
            with open(self.paths[k], "rb") as f:
                f.seek(local)
                chunk = f.read(size if k == self.n else min(size, self.part_size - local))
            if not chunk:
                raise EOFError(f"Phần .{k:03d} thiếu dữ liệu; có thể tải chưa xong")
            out, offset, size = out + chunk, offset + len(chunk), size - len(chunk)
        return out


def entries(z):
    """Mục lục của file zip: tên, kiểu nén, CRC, kích thước nén, kích thước gốc, vị trí."""
    if not z.has(z.cd_offset, z.cd_size):
        sys.exit("Mục lục của file zip nằm ở phần chưa tải")
    b, p = z.read(z.cd_offset, z.cd_size), 0
    while p < len(b):
        method, crc, csize, size, n_name, n_extra, n_comment = struct.unpack("<H4xIIIHHH", b[p + 10:p + 34])
        offset = struct.unpack("<I", b[p + 42:p + 46])[0]
        name = b[p + 46:p + 46 + n_name].decode("utf-8", "replace")
        extra, q = b[p + 46 + n_name:p + 46 + n_name + n_extra], 0
        while q + 4 <= len(extra):
            kind, length = struct.unpack("<HH", extra[q:q + 4])
            if kind == 1:                                                   # zip64: chỉ ghi những trường vượt 4 GB, theo thứ tự này
                big = list(struct.unpack(f"<{length // 8}Q", extra[q + 4:q + 4 + length // 8 * 8]))
                size = big.pop(0) if size == 0xFFFFFFFF else size
                csize = big.pop(0) if csize == 0xFFFFFFFF else csize
                offset = big.pop(0) if offset == 0xFFFFFFFF else offset
            q += 4 + length
        yield name, method, crc, csize, size, offset
        p += 46 + n_name + n_extra + n_comment


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("parts")
    ap.add_argument("out")
    ap.add_argument("--match", default="annotation/", help="chỉ lấy file có đường dẫn chứa chuỗi này (mặc định: annotation/)")
    a = ap.parse_args()
    z, out = Parts(a.parts), Path(a.out).resolve()
    done = skipped = existing = 0
    for name, method, crc, csize, size, offset in entries(z):
        if a.match not in name or name.endswith("/"):
            continue
        dest = (out / name).resolve()
        if out not in dest.parents or method not in (0, 8):
            sys.exit(f"Mục không hợp lệ trong file zip: {name}")
        if dest.is_file() and dest.stat().st_size == size:
            existing += 1
            continue
        if not z.has(offset, 30):
            skipped += 1
            continue
        start = offset + 30 + sum(struct.unpack("<HH", z.read(offset, 30)[26:30]))
        if csize and not z.has(start, csize):
            skipped += 1
            continue
        data = z.read(start, csize)
        data = zlib.decompress(data, -15) if method == 8 else data
        if zlib.crc32(data) != crc:
            sys.exit(f"Sai CRC: {name}; phần tải về có thể bị hỏng")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        done += 1
        if done % 2000 == 0:
            print(f"  {done:,} file", flush=True)
    if not done + skipped + existing:
        sys.exit(f"Không có file nào chứa '{a.match}' trong đường dẫn")
    print(f"Đã giải nén {done:,} file; có sẵn {existing:,}; bỏ qua {skipped:,} vì nằm ở phần chưa tải")


if __name__ == "__main__":
    main()
