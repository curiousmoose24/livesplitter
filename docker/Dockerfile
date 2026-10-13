# Concert Splitter: one image, GPU (GTX 1080 / sm_61) with CPU fallback.
# Build from the repo root:  docker build -f docker/Dockerfile -t concert-splitter .

ARG PYTHON_IMAGE=python:3.14.7-slim-trixie

# --- build: a virtualenv with torch (CUDA wheels) and the dependencies ---------------------
# Not the app: this ~12 GB venv is copied into the runtime as one layer, so it must only
# change with pyproject.toml or the torch version. With the app in it, every code change
# made a new 12 GB layer (and each rebuild left another one on the disk).
FROM ${PYTHON_IMAGE} AS build

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_ROOT_USER_ACTION=ignore PIP_NO_CACHE_DIR=1
RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH

# torch 2.14.1+cu126 still ships sm_60 kernels, which run on the GTX 1080 (sm_61).
# Newer CUDA builds drop Pascal: `cs check --build` below fails the build if so.
# CPU-only image (several GB smaller, much slower analysis):
#   --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu --build-arg REQUIRE_SM61=false
ARG TORCH_VERSION=2.14.1
ARG TORCH_INDEX=https://download.pytorch.org/whl/cu126
RUN pip install "torch==${TORCH_VERSION}" --index-url "${TORCH_INDEX}"

COPY pyproject.toml /src/
RUN python -c "import tomllib; p = tomllib.load(open('/src/pyproject.toml', 'rb'))['project']; \
print('\n'.join(p['dependencies'] + p['optional-dependencies']['whisper']))" > /tmp/requirements.txt \
    && pip install -r /tmp/requirements.txt "yt-dlp[default]" "torch==${TORCH_VERSION}"

# --- runtime -------------------------------------------------------------------------------
FROM ${PYTHON_IMAGE}

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg flac gosu libchromaprint-tools \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --uid 1000 --user-group --home-dir /config --no-create-home \
       --shell /usr/sbin/nologin app
# yt-dlp needs a JavaScript runtime for YouTube; deno is its default.
COPY --from=denoland/deno:bin-2.9.7 /deno /usr/local/bin/deno
COPY --from=build /opt/venv /opt/venv

# The app on top: a small layer, the only one a code change rebuilds.
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_ROOT_USER_ACTION=ignore PIP_NO_CACHE_DIR=1
COPY pyproject.toml README.md /src/
COPY concert_splitter /src/concert_splitter
RUN /opt/venv/bin/pip install --no-deps /src && rm -rf /src
ARG REQUIRE_SM61=true
RUN if [ "${REQUIRE_SM61}" = true ]; then /opt/venv/bin/cs check --build; fi
COPY docker/entrypoint.sh docker/healthcheck.py /

# Caches go to the config volume (SSD; site-packages isn't writable for the app user).
# LD_LIBRARY_PATH: cuBLAS/cuDNN from torch's wheels, for faster-whisper's CTranslate2.
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore \
    XDG_CACHE_HOME=/config/cache \
    NUMBA_CACHE_DIR=/config/cache/numba \
    LD_LIBRARY_PATH=/opt/venv/lib/python3.14/site-packages/nvidia/cublas/lib:/opt/venv/lib/python3.14/site-packages/nvidia/cudnn/lib \
    CS_INPUT_DIR=/input \
    CS_OUTPUT_DIR=/output \
    CS_CONFIG_DIR=/config \
    CS_WORK_DIR=/work \
    CS_API_PORT=8765 \
    CS_UPDATE_YTDLP=true \
    PUID=1000 \
    PGID=1000

EXPOSE 8765
HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
    CMD ["python", "/healthcheck.py"]

ENTRYPOINT ["/entrypoint.sh"]
CMD ["cs", "serve"]
