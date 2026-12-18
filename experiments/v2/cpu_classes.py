"""List the logical processors of this Windows machine with their efficiency class (higher = faster core)."""
import ctypes
import json
from ctypes import wintypes


def cpu_sets():
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    f = k32.GetSystemCpuSetInformation
    f.argtypes = [ctypes.c_void_p, wintypes.ULONG, ctypes.POINTER(wintypes.ULONG), wintypes.HANDLE, wintypes.ULONG]
    f.restype = wintypes.BOOL
    n = wintypes.ULONG(0)
    f(None, 0, ctypes.byref(n), None, 0)
    buf = (ctypes.c_ubyte * n.value)()
    if not f(buf, n, ctypes.byref(n), None, 0):
        raise OSError(ctypes.get_last_error())
    out, off = [], 0
    raw = bytes(buf)
    while off < n.value:
        size = int.from_bytes(raw[off:off + 4], "little")
        # SYSTEM_CPU_SET_INFORMATION.CpuSet: Id(4) Group(2) LogicalProcessorIndex(1) CoreIndex(1)
        # LastLevelCacheIndex(1) NumaNodeIndex(1) EfficiencyClass(1) ...
        base = off + 8
        cid = int.from_bytes(raw[base:base + 4], "little")
        lp = raw[base + 6]
        core = raw[base + 7]
        eff = raw[base + 10]
        out.append({"id": cid, "logical": lp, "core": core, "efficiency_class": eff})
        off += size
    return out


if __name__ == "__main__":
    print(json.dumps(cpu_sets()))
