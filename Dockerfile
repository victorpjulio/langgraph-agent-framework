# docker.apple.com/base-images/..., not python:3.14-slim (even via the
# upstream mirror) — confirmed by hand across a long debugging session that
# a generic Debian-slim image has no working DNS resolution *inside* any
# vessel container on this network, regardless of vessel-level config
# (dns_nameserver override, builder VM recreation, service restarts — none
# of it changed anything). Apple's own SDP base images bake in whatever
# network/proxy/cert config is actually needed to work on this network — the
# same pattern already proven working in a real, separate repo
# (sre-gpt-tool-kafka's own Dockerfile). If you're building this outside an
# Apple network, swap back to a plain `python:3.11-slim`-class image.
FROM docker.apple.com/base-images/ubi10-minimal/python3.11-runtime
USER root
WORKDIR /app

# Even the SDP base image didn't fix DNS *inside* a running container — that
# turned out to be a broken vessel-dns/CoreDNS relay on this network, not a
# base-image or registry problem (confirmed by hand: `vessel run`'s own image
# PULLS work, since those resolve via vesseld's host-side logic; a plain
# `RUN` step executing inside the container's own network namespace never
# could resolve anything, regardless of index/registry/base-image changes).
# So: install from a pre-fetched wheelhouse instead of hitting any index at
# all. docker-wheels/ is built on the host (real, working DNS there) via:
#   pip download --index-url https://pypi.apple.com/simple \
#     --platform manylinux2014_aarch64 --platform manylinux_2_17_aarch64 \
#     --platform manylinux_2_27_aarch64 --platform manylinux_2_28_aarch64 \
#     --platform manylinux_2_31_aarch64 --platform manylinux_2_34_aarch64 \
#     --python-version 311 --implementation cp --abi cp311 \
#     --only-binary=:all: -d docker-wheels hatchling <every core dependency, exact-pinned>
# Multiple --platform flags matter: a first attempt using only
# manylinux2014_aarch64 wrongly concluded psycopg-binary==3.3.6 (the exact
# pin this project already uses) had no Linux/aarch64 wheel at all — it
# does, just published under a newer glibc baseline
# (manylinux_2_27/manylinux_2_28), which the narrower probe never checked.
# Confirmed by hand before trusting a "no wheel available" result: always
# probe every relevant manylinux baseline, not just the oldest one, before
# concluding a package needs a different version.
# --no-build-isolation is required: pip's own build-isolation step spins up
# a *separate* venv and tries to fetch build deps (hatchling) from a real
# index even with --no-index on the outer install — pre-installing hatchling
# into the main env first and skipping isolation avoids that entirely.
# If you're building this outside an Apple network with working in-container
# DNS, delete docker-wheels/ and use a plain `pip install --index-url ... .`
# instead — this whole approach is an environment accommodation.
COPY docker-wheels/ /tmp/wheels/
COPY pyproject.toml ./
COPY framework/ framework/
RUN pip install --no-cache-dir --no-index --find-links=/tmp/wheels hatchling && \
    pip install --no-cache-dir --no-index --find-links=/tmp/wheels --no-build-isolation . && \
    rm -rf /tmp/wheels

COPY examples/ examples/
COPY skills/ skills/

ENTRYPOINT ["langgraph-agent"]
CMD ["list"]
