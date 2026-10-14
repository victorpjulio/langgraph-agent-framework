# docker.apple.com/base-images/..., not python:3.14-slim (even via the
# upstream mirror) — confirmed by hand across a long debugging session that
# a generic Debian-slim image has no working DNS resolution *inside* any
# vessel container on this network, regardless of vessel-level config
# (dns_nameserver override, builder VM recreation, service restarts — none
# of it changed anything). Apple's own SDP base images bake in whatever
# network/proxy/cert config is actually needed to work on this network — the
# same pattern already proven working in a real, separate repo
# (sre-gpt-tool-kafka's own Dockerfile). This is an environment
# accommodation, not swappable for a plain `python:3.11-slim` outside an
# Apple network — see the note below the RUN block: this project's exact
# dependency pins (langchain-core==1.6.3 confirmed by hand, likely more of
# the LangChain/LangGraph ecosystem) don't exist on public PyPI at all, only
# on pypi.apple.com's own build/mirror. Building this for real outside
# Apple's network needs re-resolving dependencies against public PyPI from
# scratch, not just an index-URL swap — a real, separate piece of work, not
# done here.
#
# Pinned to a specific digest, not the bare `:latest` tag — confirmed by
# hand this matters: BuildKit's own cache-key check for a bare-tag FROM
# still needs to verify the tag's *current* digest via a remote manifest
# HEAD request, which goes through the same broken in-VM DNS path as any
# other in-container network call. A digest pin is content-addressed and
# immutable, so once it's cached locally (`vessel pull
# docker.apple.com/base-images/ubi10-minimal/python3.11-runtime` — resolves
# via the host's working DNS, not the broken in-VM path), BuildKit never
# needs to re-check it. Re-run that `vessel pull` and update this digest by
# hand if Apple ever republishes this image and you want the newer one —
# don't drop back to a bare tag to "simplify" this, it reintroduces the
# exact failure this pin exists to avoid.
#
# Republished again 2026-10-13 (previous pin bd816929 stopped resolving; build with the new pin verified) and 2026-10-08 (previous pin, 4ee978d6, no longer
# resolvable. The current digest is the top-level `digest` of `vessel image inspect` on the image after a `vessel pull`.
FROM docker.apple.com/base-images/ubi10-minimal/python3.11-runtime@sha256:d2ea041c5d365b5fb0f9f7854a6765ae404140eb9f262520ece0a44e0532444c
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
# Building this outside an Apple network needs both a different base image
# AND re-resolved dependency versions against public PyPI (see the FROM
# line's own note above) — deleting docker-wheels/ alone isn't enough.
COPY docker-wheels/ /tmp/wheels/
COPY pyproject.toml ./
COPY framework/ framework/
RUN pip install --no-cache-dir --no-index --find-links=/tmp/wheels hatchling && \
    pip install --no-cache-dir --no-index --find-links=/tmp/wheels --no-build-isolation . && \
    rm -rf /tmp/wheels

COPY examples/ examples/
COPY skills/ skills/

# docker-entrypoint.sh patches /etc/resolv.conf at container start (vessel's
# own DNS relay is dead on this network — see the script's own comment) then
# execs the real command. Every downstream image's own ENTRYPOINT must
# invoke this script rather than langgraph-agent directly, or its own
# container will hit the exact same broken-DNS failure the framework image
# fixes for itself here.
COPY docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh
RUN chmod +x /usr/local/bin/docker-entrypoint.sh

ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh", "langgraph-agent"]
CMD ["list"]
