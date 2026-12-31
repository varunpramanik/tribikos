# Tribikos — Serialized Build, Test, and Development Makefile
# Target Hardware Guardrails: Intel Core i5-7360U (Kaby Lake, P = 2 physical cores,
# 4 threads, AVX2 + FMA, NO AVX-512, 7.6 GiB RAM).
# Always run heavy installs, builds, and test suites sequentially (never use -j).

.NOTPARALLEL:
.PHONY: help setup build-mojo test lint check dev

PHYSICAL_CORES := 2
NODE_OPTIONS := --max-old-space-size=2048
# Mojo 1.3.0 rejects `--target-cpu native` ("unknown target CPU 'native'").
# On x86_64 hosts, default to `skylake` for Kaby Lake x86-64-v3 (256-bit AVX2 + FMA,
# 0 AVX-512 zmm). On non-x86_64 hosts (e.g., arm64), omit `--target-cpu` unless
# MOJO_TARGET_CPU is explicitly overridden (resolves TD-03).
HOST_ARCH := $(shell uname -m)
ifeq ($(HOST_ARCH),x86_64)
MOJO_TARGET_CPU ?= skylake
endif
MOJO_TARGET_CPU_FLAG := $(if $(MOJO_TARGET_CPU),--target-cpu $(MOJO_TARGET_CPU),)

MOJO_SRC := src/mojo/tribikos_kernels.mojo
MOJO_SO := src/tribikos/tribikos_kernels.so

export TRIBIKOS_WORKERS := $(PHYSICAL_CORES)
export NODE_OPTIONS

help:
	@echo "Tribikos Makefile targets (serialized for 2-core / 7.6 GiB RAM Kaby Lake):"
	@echo "  make setup       Sync Python + Mojo 1.3+ environment via uv"
	@echo "  make build-mojo  Compile src/mojo/tribikos_kernels.mojo -> src/tribikos/tribikos_kernels.so"
	@echo "  make test        Run pytest verification suite"
	@echo "  make lint        Run ruff lint and mypy static type checks"
	@echo "  make check       Run lint followed sequentially by test"
	@echo "  make dev         Start local workbench dev servers (wired in Milestone 3)"

setup:
	uv sync

build-mojo:
	@if [ ! -f "$(MOJO_SRC)" ]; then \
		echo "Skipping build-mojo: $(MOJO_SRC) is scheduled for Milestone 2.5."; \
	else \
		uv run --no-sync mojo build "$(MOJO_SRC)" \
			--emit shared-lib \
			$(MOJO_TARGET_CPU_FLAG) \
			-o "$(MOJO_SO)"; \
	fi

test:
	uv run pytest -v

lint:
	uv run ruff check src tests
	uv run mypy src

check: lint test

dev:
	@echo "Tribikos dev server (FastAPI + Vite, NODE_OPTIONS=$(NODE_OPTIONS), PHYSICAL_CORES=$(PHYSICAL_CORES)) will be wired in Milestone 3."
	@uv run tribikos --status
