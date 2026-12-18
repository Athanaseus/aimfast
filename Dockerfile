FROM python:3.12-slim

WORKDIR /app

# Install uv for fast package installation
COPY --from=ghcr.io/astral-sh/uv:0.4.30 /uv /usr/local/bin/uv

# Copy package files
COPY pyproject.toml uv.lock README.rst LICENSE MANIFEST.in ./
COPY aimfast/ aimfast/

# A C toolchain is required: astLib, a core aimfast dependency, ships no wheel and builds a
# C extension (imhfile.c, its IRAF image reader). Without it the build dies with
# "No such file or directory: 'gcc'", and with gcc alone it then cannot find stdio.h,
# so the libc headers are needed too -- hence build-essential rather than bare gcc.
# bdsf, the other compiled dependency, does publish manylinux wheels for
# cp310-cp314, so no Fortran toolchain is needed on top of this.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install package with all dependencies using the locked uv environment.
# `all` pulls the source finders (AegeanTools, bdsf, breizorro[all]) so that
# `aimfast source-finder` can actually run one: without them it raises
# "Source finding module is not installed".
RUN uv sync --frozen --extra all

# Ensure the venv-installed CLI is available
ENV PATH="/app/.venv/bin:${PATH}"

# Make CLI available
CMD ["aimfast", "--help"]
