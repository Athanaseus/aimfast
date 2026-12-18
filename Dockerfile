FROM python:3.12-slim

WORKDIR /app

# Install uv for fast package installation
COPY --from=ghcr.io/astral-sh/uv:0.4.30 /uv /usr/local/bin/uv

# Copy package files
COPY pyproject.toml uv.lock README.rst LICENSE MANIFEST.in ./
COPY aimfast/ aimfast/

# Install package with all dependencies using the locked uv environment.
# `all` pulls the source finders (AegeanTools, bdsf, breizorro[all]) so that
# `aimfast source-finder` can actually run one: without them it raises
# "Source finding module is not installed".
#
# No apt build chain is needed. bdsf is the only compiled dependency here and
# publishes manylinux wheels for cp310-cp314, so pip never reaches its Fortran
# sources. Add gfortran + libboost-python-dev here only if that stops being true.
RUN uv sync --frozen --extra all

# Ensure the venv-installed CLI is available
ENV PATH="/app/.venv/bin:${PATH}"

# Make CLI available
CMD ["aimfast", "--help"]
