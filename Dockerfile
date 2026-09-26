# docker.apple.com/base-images/..., not python:3.14-slim (even via the
# upstream mirror) — confirmed by hand across a long debugging session that
# a generic Debian-slim image has no working DNS resolution *inside* any
# vessel container on this network, regardless of vessel-level config
# (dns_nameserver override, builder VM recreation, service restarts — none
# of it changed anything). Apple's own SDP base images bake in whatever
# network/proxy/cert config is actually needed to work on this network — the
# same pattern already proven working in a real, separate repo
# (sre-gpt-tool-kafka's own Dockerfile). If you're building this outside an
# Apple network, swap back to a plain `python:3.11-slim`-class image and
# drop the `--index-url`/`USER root` lines below — this file is an
# environment accommodation, not a framework requirement.
FROM docker.apple.com/base-images/ubi10-minimal/python3.11-runtime
USER root
WORKDIR /app

COPY pyproject.toml ./
COPY framework/ framework/
RUN pip install --no-cache-dir --index-url https://pypi.apple.com/simple .

COPY examples/ examples/
COPY skills/ skills/

ENTRYPOINT ["langgraph-agent"]
CMD ["list"]
