"""Read chromosome lengths and half-open hg38 slices using either 2bit backend."""


class _Chromosome:
    def __init__(self, handle, name, size):
        self.handle = handle
        self.name = name
        self.size = size

    def __len__(self):
        return self.size

    def __getitem__(self, key):
        start, end, step = key.indices(self.size)
        if step != 1:
            raise ValueError("expected a contiguous chromosome slice")
        return self.handle.sequence(self.name, start, end) if end > start else ""


class _Py2BitFile:
    def __init__(self, path):
        import py2bit
        self.handle = py2bit.open(str(path))
        self.lengths = self.handle.chroms()

    def __getitem__(self, name):
        return _Chromosome(self.handle, name, self.lengths[name])

    def close(self):
        self.handle.close()


def open_twobit(path, backend=None):
    if backend in (None, "twobitreader"):
        try:
            from twobitreader import TwoBitFile
        except ImportError:
            if backend == "twobitreader":
                raise
        else:
            return TwoBitFile(str(path))
    if backend in (None, "py2bit"):
        return _Py2BitFile(path)
    raise ValueError(f"unknown 2bit backend {backend!r}")
