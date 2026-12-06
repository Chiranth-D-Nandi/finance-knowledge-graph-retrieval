.PHONY: all acquire ingest index eval test dev clean lint build-bitvecdb test-bitvecdb reproduce

PYTHON ?= python

acquire:
	$(PYTHON) scripts/acquire_data.py --scope minimal

ingest:
	$(PYTHON) -m src.ingest.pipeline

index:
	$(PYTHON) scripts/build_indexes.py

eval:
	$(PYTHON) -m eval.run_all

test:
	pytest -v --cov=src --cov=backend

build-bitvecdb:
	cmake -S bitvecdb -B bitvecdb/build -DCMAKE_BUILD_TYPE=Release
	cmake --build bitvecdb/build -j 8

test-bitvecdb: build-bitvecdb
	./bitvecdb/build/test_engine_unit
	./bitvecdb/build/test_crash_consistency eval/bitvecdb_crash_report.json
	$(PYTHON) eval/sqlite_wal_control.py
	pytest -v -o addopts="" tests/unit/test_bitvecdb_integration.py

reproduce: test-bitvecdb
	$(PYTHON) -m eval.benchmark_bitvecdb_vs_pgvector --n-vecs 20000 --dim 128 --n-queries 40

dev:
	uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

frontend-dev:
	cd frontend && npm run dev

frontend-build:
	cd frontend && npm run build

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type d -name ".pytest_cache" -exec rm -rf {} +
