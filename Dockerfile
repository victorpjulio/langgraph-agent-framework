FROM python:3.14-slim
WORKDIR /app

COPY pyproject.toml ./
COPY framework/ framework/
RUN pip install --no-cache-dir .

COPY examples/ examples/
COPY skills/ skills/

ENTRYPOINT ["langgraph-agent"]
CMD ["list"]
