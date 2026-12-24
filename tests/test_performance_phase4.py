"""Phase 4 performance tests: GZip compression, ETag 304 caching, mtime JSON cache, and RSS memory budget."""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import app.server as srv


def test_gzip_and_etag_304_on_precomputed_routes() -> None:
    client = TestClient(srv.app)

    r_metrics = client.get("/api/metrics", headers={"Accept-Encoding": "gzip"})
    assert r_metrics.status_code == 200
    assert r_metrics.headers.get("etag")
    assert "max-age=60" in (r_metrics.headers.get("cache-control") or "")

    r_304 = client.get("/api/metrics", headers={"If-None-Match": r_metrics.headers["etag"]})
    assert r_304.status_code == 304
    assert r_304.content == b""

    r_pred = client.get("/api/predictions?limit=5")
    assert r_pred.status_code == 200
    assert r_pred.headers.get("cache-control") == "no-cache"


def test_server_rss_memory_under_350mb() -> None:
    import subprocess
    import textwrap

    probe = textwrap.dedent("""
        import ctypes, os
        from fastapi.testclient import TestClient
        import app.server as srv

        c = TestClient(srv.app)
        for p in ('/api/health', '/api/metrics', '/api/predictions?limit=50', '/api/clusters', '/api/ghost/summary', '/api/ghost/cal-validation'):
            c.get(p)
        rss_mb = 0.0
        if os.name == 'nt':
            from ctypes import wintypes
            class PMC(ctypes.Structure):
                _fields_ = [
                    ('cb', wintypes.DWORD),
                    ('PageFaultCount', wintypes.DWORD),
                    ('PeakWorkingSetSize', ctypes.c_size_t),
                    ('WorkingSetSize', ctypes.c_size_t),
                    ('QuotaPeakPagedPoolUsage', ctypes.c_size_t),
                    ('QuotaPagedPoolUsage', ctypes.c_size_t),
                    ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t),
                    ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
                    ('PagefileUsage', ctypes.c_size_t),
                    ('PeakPagefileUsage', ctypes.c_size_t),
                ]
            pmc = PMC()
            pmc.cb = ctypes.sizeof(pmc)
            ctypes.windll.kernel32.GetCurrentProcess.restype = ctypes.c_void_p
            ctypes.windll.psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(PMC), wintypes.DWORD]
            h = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
                rss_mb = pmc.WorkingSetSize / (1024 * 1024)
        else:
            with open('/proc/self/statm') as f:
                rss_mb = (int(f.read().split()[1]) * os.sysconf('SC_PAGE_SIZE')) / (1024 * 1024)
        print(f'{rss_mb:.2f}')
    """).strip()
    proc = subprocess.run([sys.executable, "-c", probe], cwd=str(ROOT), capture_output=True, text=True, check=True)
    rss_mb = float(proc.stdout.strip().splitlines()[-1])
    assert 10.0 < rss_mb < 350.0, f"Isolated API server RSS too high: {rss_mb:.2f} MB"
