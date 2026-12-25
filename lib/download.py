"""Polite downloads for stage 00."""

import gzip
import time
import urllib.request


def get(url):
    """one request at a time; waits when the service is busy and stops when it refuses"""
    for i in range(6):
        try:
            r = urllib.request.urlopen(
                urllib.request.Request(url, headers={"User-Agent": "research-script", "Accept-Encoding": "gzip"}), timeout=300
            )
            b = r.read()
            return gzip.decompress(b) if r.headers.get("Content-Encoding") == "gzip" else b
        except Exception as e:
            print("wait", i, type(e).__name__, getattr(e, "code", ""), flush=True)
            time.sleep(20 * (i + 1))
    raise SystemExit("refused; stopped")
