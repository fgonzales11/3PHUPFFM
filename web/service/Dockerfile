# Build context: the repository root. Dockerfile.dockerignore lists what it may contain.
FROM python:3.12-slim

WORKDIR /app
COPY web/service/requirements.txt web/service/
RUN pip install --no-cache-dir -r web/service/requirements.txt

COPY model model
COPY networks networks
COPY web web

RUN useradd --no-create-home viewer
USER viewer

# One PyTorch thread: more of them only compete for the single CPU of the container.
ENV PYTHONPATH=model:web PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
EXPOSE 8080
CMD ["python", "-m", "service.server"]
