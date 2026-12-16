"""Seconds and memory to score one photo against the whole list on the CPU, as a server without
a GPU would: the float16 file stays memory-mapped and is turned to float32 one chunk at a time.
Usage: time_cpu.py THREADS [--tower]   (--tower also times the 336 px image pass)"""
import ctypes, ctypes.wintypes as w, json, sys, time
import numpy as np
from common import ROOT, WORK


class Mem(ctypes.Structure):
    _fields_ = [("cb", w.DWORD), ("faults", w.DWORD)] + [(n, ctypes.c_size_t) for n in (
        "peak_ws", "ws", "qpp", "qp", "qpnp", "qnp", "pagefile", "peak_pagefile")]


def memory():
    """(resident now, peak resident, peak private) in GB. Resident counts the mapped file's
    pages, which the system can take back; private is what the process itself must have."""
    m = Mem(); m.cb = ctypes.sizeof(m)
    k = ctypes.windll.kernel32; k.GetCurrentProcess.restype = w.HANDLE
    k.K32GetProcessMemoryInfo.argtypes = [w.HANDLE, ctypes.c_void_p, w.DWORD]
    assert k.K32GetProcessMemoryInfo(k.GetCurrentProcess(), ctypes.byref(m), m.cb)
    return [round(x / 2**30, 2) for x in (m.ws, m.peak_ws, m.peak_pagefile)]


def main(threads, tower):
    import torch
    torch.set_num_threads(threads)
    print("threads", threads, "| memory GB (now, peak, peak private): start", memory())
    from rollup import Tree
    t0 = time.perf_counter()
    leaf = np.load(WORK / "list.npz")["leaf"]
    tree = Tree(leaf)
    v = np.load(WORK / "vectors.f16.npy", mmap_mode="r", allow_pickle=False)
    rows = torch.as_tensor(leaf[:, -1] > 0)
    print(f"list ready {time.perf_counter() - t0:.1f}s, memory", memory())
    x = np.random.default_rng(0).normal(size=(3, 1024)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)

    def score(q, chunk=32768):
        q = torch.as_tensor(q)
        out = torch.empty(len(q), len(v))
        for a in range(0, len(v), chunk):
            part = torch.from_numpy(np.array(v[a:a + chunk])).float()
            out[:, a:a + chunk] = q @ part.T
        return out
    for n in (1, 3):
        took, rolled = [], []
        for _ in range(8):
            t0 = time.perf_counter(); s = score(x[:n]); t1 = time.perf_counter()
            tree.best(tree.chances(tree.leaves(98.86 * s))); t2 = time.perf_counter()
            took.append(t1 - t0); rolled.append(t2 - t1)
        print(f"{n} photo(s): first {took[0]:.2f}s, then compare {np.median(took[1:]):.2f}s + "
              f"roll up {np.median(rolled[1:]):.2f}s; memory", memory())
    if tower:
        from PIL import Image
        from mycomap_vision.models import load_backbone
        net = load_backbone("bioclip-2.5-336")
        f = [Image.open(p).convert("RGB") for p in sorted((ROOT / "photos").glob("*.jpg"))[:4]]
        took = []
        for im in f:
            t0 = time.perf_counter(); net.encode([im]); took.append(time.perf_counter() - t0)
        print(f"image pass {np.median(took[1:]):.2f}s a photo; memory", memory())


if __name__ == "__main__":
    main(int(sys.argv[1]), "--tower" in sys.argv)
