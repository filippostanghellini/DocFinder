#!/usr/bin/env python3
"""Redirect WebKitGTK's compiled-in helper directory inside the AppImage.

WebKitGTK spawns WebKitWebProcess/WebKitNetworkProcess from a path baked into
libwebkit2gtk at build time. The AppImage mount path changes every run, so the
path is replaced with the fixed /tmp symlink created by AppRun.
"""

from __future__ import annotations

import sys


def main() -> int:
    if len(sys.argv) != 4:
        print("usage: relocate-webkit.py LIBWEBKIT OLDPATH NEWPATH", file=sys.stderr)
        return 2

    library, old_path, new_path = sys.argv[1:4]
    old = old_path.encode()
    new = new_path.encode()
    if len(new) > len(old):
        print(
            f"relocate-webkit: {new_path!r} is longer than {old_path!r}; "
            "the path is replaced in place and cannot grow",
            file=sys.stderr,
        )
        return 1

    with open(library, "rb") as handle:
        data = handle.read()

    hits = data.count(old)
    if hits == 0:
        print(
            f"relocate-webkit: {old_path!r} not found in {library}; "
            "the web process would not start",
            file=sys.stderr,
        )
        return 1

    with open(library, "wb") as handle:
        handle.write(data.replace(old, new + b"\0" * (len(old) - len(new))))

    print(f"relocate-webkit: redirected {hits} path(s) to {new_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
