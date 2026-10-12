#!/bin/sh
# Run as PUID:PGID (linuxserver-style), after updating yt-dlp (YouTube breaks old ones).
set -eu

log() { printf '{"level": "INFO", "logger": "entrypoint", "msg": "%s"}\n' "$*"; }

if [ "${CS_UPDATE_YTDLP:-true}" = true ] && [ "$(id -u)" = 0 ]; then
    before=$(yt-dlp --version 2>/dev/null || echo none)
    if pip install --quiet --upgrade --timeout 20 --retries 1 "yt-dlp[default]" >/dev/null 2>&1; then
        log "yt-dlp ${before} -> $(yt-dlp --version)"
    else
        log "yt-dlp update failed (offline?), keeping ${before}"
    fi
fi

umask "${UMASK:-022}"
if [ "$(id -u)" != 0 ]; then
    exec "$@"  # started with `user:` in compose: nothing to remap
fi

PUID=${PUID:-1000}
PGID=${PGID:-1000}
groupmod --non-unique --gid "$PGID" app
usermod --non-unique --uid "$PUID" --gid "$PGID" app >/dev/null

# Only the state volumes are ours to chown: /input and /output are media, never touched.
for dir in /config /work; do
    mkdir -p "$dir"
    if [ "$(stat -c %u:%g "$dir")" != "$PUID:$PGID" ]; then
        log "chown $dir to $PUID:$PGID"
        chown -R "$PUID:$PGID" "$dir"
    fi
done

exec gosu app "$@"
