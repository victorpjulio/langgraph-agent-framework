# Standard Debian-based Python image. Public PyPI works fine during builds
# (standard Docker resolves hostnames from inside the build container).
# Pinning by digest is unnecessary — the tag is resolved via the host's DNS
# (BuildKit pulls images on the host, not inside the container namespace).
#
# The dependency pins in pyproject.toml resolve against public PyPI at their
# exact versions (verified 2026-12-04: all 25 pins exist at their pinned
# versions on pypi.org).
FROM python:3.11-slim-bookworm
USER root
WORKDIR /app

# --no-build-isolation is required: pip's own build-isolation step spins up
# a *separate* venv and tries to fetch build deps (hatchling) from a real
# index even with --no-index on the outer install — pre-installing hatchling
# into the main env first and skipping isolation avoids that entirely.
COPY pyproject.toml ./
COPY framework/ framework/
RUN pip install --no-cache-dir hatchling && \
    pip install --no-cache-dir --no-build-isolation .

COPY examples/ examples/
COPY skills/ skills/

# docker-entrypoint.sh patches /etc/resolv.conf at container start if
# DNS_SERVERS is set (opt-in, not needed on standard Docker) then execs
# the real command. Every downstream image's own ENTRYPOINT must invoke
# this script rather than langgraph-agent directly, for the auth-token
# pass-through (--auth api-key when AGENT_AUTH_TOKEN is set).
COPY docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh
RUN chmod +x /usr/local/bin/docker-entrypoint.sh

ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh", "langgraph-agent"]
CMD ["list"]
