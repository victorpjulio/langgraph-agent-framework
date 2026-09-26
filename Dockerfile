# docker-upstream.apple.com, not python:3.14-slim directly — confirmed by
# hand that this network's vessel-compat path times out reaching public
# Docker Hub (registry-1.docker.io) directly, while both `vessel pull` and
# a bare `docker pull` reach Apple's third-party-image mirror fine. If
# you're building this outside an Apple network, swap back to the bare
# `python:3.14-slim` — this line is an environment accommodation, not a
# framework requirement.
FROM docker-upstream.apple.com/python:3.14-slim
WORKDIR /app

COPY pyproject.toml ./
COPY framework/ framework/
# --index-url pypi.apple.com, not public PyPI directly — same class of
# network issue as the FROM line above: this repo's own pyproject.toml
# already routes `uv` through pypi.apple.com for local dev, but a plain
# `pip install .` has no config file to inherit that from, and got stuck
# ~150s on "Installing build dependencies" before failing outright when
# pointed at public PyPI. Environment accommodation, not a framework
# requirement — drop --index-url outside an Apple network.
RUN pip install --no-cache-dir --index-url https://pypi.apple.com/simple .

COPY examples/ examples/
COPY skills/ skills/

ENTRYPOINT ["langgraph-agent"]
CMD ["list"]
