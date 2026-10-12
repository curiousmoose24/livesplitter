"""Ask Shazam what one audio clip is: ``python -m concert_splitter.signals.shazam_probe CLIP``.

Run as its own process by ``fingerprint``: shazamio is unofficial and has native parts
(its pinned core build segfaults on Python 3.14), so a crash or hang here must not take
the worker down. Prints ``{"title": ..., "artist": ...}``, or ``{}`` for no match.
Exit status 3: shazamio is not installed.
"""

from __future__ import annotations

import asyncio
import json
import sys

NOT_INSTALLED = 3


def main(argv: list[str]) -> int:
    try:
        from shazamio import Shazam
    except ImportError:
        print("shazamio is not installed", file=sys.stderr)
        return NOT_INSTALLED
    answer = asyncio.run(Shazam().recognize(argv[0]))
    track = answer.get("track") or {}
    found = {"title": track["title"], "artist": track.get("subtitle")} if track.get("title") else {}
    json.dump(found, sys.stdout)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
