FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp/matplotlib

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg fonts-dejavu-core tzdata \
    && apt-get clean \
    && useradd --create-home --uid 10001 app

WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir --require-hashes -r requirements.txt

COPY assets/music/ assets/music/
COPY config/ config/
COPY core/ core/
COPY niches/ niches/
COPY pipeline/ pipeline/
COPY prompts/ prompts/
COPY services/ services/
COPY cli/ cli/
RUN mkdir -p /app/state /app/output /app/secrets \
    && chown -R app:app /app

ENV XDG_CACHE_HOME=/tmp/.cache
USER app
ENTRYPOINT ["python", "-m", "cli.runner"]
CMD ["--config", "/app/config/schedule.yaml"]
