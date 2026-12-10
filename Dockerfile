FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    FORCE_CPU=1 \
    DEVICE=cpu \
    EMBEDDING_BACKEND=hf_api \
    RERANKER_BACKEND=onnx \
    RERANKER_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

ARG REQUIREMENTS_FILE=requirements-prod.txt
COPY requirements-prod.txt requirements.txt ./
RUN pip install --no-cache-dir -r "${REQUIREMENTS_FILE}"

# Copy & build BitVecDB C++17 pybind11 extension
COPY bitvecdb/ bitvecdb/
RUN PY_EXE="$(which python)" \
    && PYBIND_DIR="$(python -c 'import pybind11; print(pybind11.get_cmake_dir())')" \
    && cmake -S bitvecdb -B bitvecdb/build -DCMAKE_BUILD_TYPE=Release -DBITVECDB_PORTABLE=ON -DPython3_EXECUTABLE="$PY_EXE" -Dpybind11_DIR="$PYBIND_DIR" \
    && cmake --build bitvecdb/build -j 2 --target _bitvecdb \
    && find bitvecdb/build -mindepth 1 -maxdepth 1 ! -name "_bitvecdb*.so" -exec rm -rf {} +

# Copy application code & runtime reference data
COPY alembic.ini pyproject.toml ./
COPY alembic/ alembic/
COPY backend/ backend/
COPY src/ src/
COPY api/ api/
COPY eval/ eval/
COPY scripts/ scripts/
COPY data/raw/entities/ data/raw/entities/
COPY data/raw/edgar/company_tickers.json data/raw/edgar/company_tickers.json
COPY data/raw/macro/ data/raw/macro/
COPY data/raw/market/ data/raw/market/
COPY data/benchmarks/ data/benchmarks/
COPY data/splits/ data/splits/

EXPOSE 8000

CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
