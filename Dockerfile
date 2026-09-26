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
RUN pip install --no-cache-dir .

COPY examples/ examples/
COPY skills/ skills/

ENTRYPOINT ["langgraph-agent"]
CMD ["list"]
