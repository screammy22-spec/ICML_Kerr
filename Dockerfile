FROM python:3.11.9-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    DDE_BACKEND=pytorch

WORKDIR /project
COPY pyproject.toml README.md LICENSE ./
COPY src/qnm_ringdown ./src/qnm_ringdown
RUN python -m pip install --no-cache-dir --upgrade pip \
    && python -m pip install --no-cache-dir .

COPY . .
ENTRYPOINT ["qnm-ringdown"]
CMD ["--help"]
