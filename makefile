# Everything runs through uv, so the tools come from the project's venv.
# Quarto too: the `quarto-cli` package in the docs group ships the binary.
UV ?= uv run
QUARTO ?= $(UV) --group docs quarto
export QUARTO_PYTHON ?= $(CURDIR)/.venv/bin/python

TESTS ?= tests plugins/transformers/tests plugins/diffusers/tests plugins/subnet/tests plugins/heteroscedastic/tests plugins/reward/tests plugins/gp/tests plugins/marglik/tests
ARGS ?=
# Port for `make docs-serve`; override with `make docs-serve PORT=...`.
PORT ?= 4200

# The word after `make version` is the new version, not a target.
ifeq (version,$(firstword $(MAKECMDGOALS)))
NEW_VERSION := $(word 2,$(MAKECMDGOALS))
$(eval $(NEW_VERSION):;@:)
endif

# laplacekit and the plugins release together, so they share one version.
VERSIONED = pyproject.toml $(wildcard plugins/*/pyproject.toml)

.PHONY: sync version test lint fix typecheck imports check docs-reference docs docs-full docs-serve clean

sync:
	uv sync --group docs

# `make version` prints the version; `make version 1.2.0` sets it in laplacekit
# and every plugin, then updates uv.lock, as `uv version` does.
version:
ifeq ($(NEW_VERSION),)
	@sed -n 's/^version = "\(.*\)"$$/\1/p' pyproject.toml
else
	@echo '$(NEW_VERSION)' | grep -Eq '^[0-9]+\.[0-9]+\.[0-9]+$$' || { echo 'usage: make version [x.y.z]'; exit 2; }
	sed -i.bak 's/^version = ".*"$$/version = "$(NEW_VERSION)"/' $(VERSIONED)
	rm -f $(addsuffix .bak,$(VERSIONED))
	uv lock --quiet
endif

# Examples:
#   make test
#   make test TESTS=tests/test_front.py ARGS='-k tune'
test:
	$(UV) pytest $(TESTS) -q $(ARGS)

lint:
	$(UV) ruff check
	$(UV) ruff format --check

# Fix lint warnings, then format (order matters).
fix:
	-$(UV) ruff check --fix
	$(UV) ruff format

typecheck:
	$(UV) ty check

imports:
	$(UV) lint-imports

# The same gate CI runs.
check: lint typecheck imports test

# torch warns that torch.jit.script is unsupported on Python 3.14+ when its own
# code calls it. Not ours, so the docs kernels ignore that one message (pytest
# does the same in pyproject.toml).
docs-reference docs docs-serve: export PYTHONWARNINGS = ignore:`torch.jit.script` is not supported:FutureWarning:torch.jit._script

docs-reference:
	$(UV) --group docs python docs/quartodoc_build.py build --config docs/_quarto.yml

# Shiki, for the post-render highlighting step, pinned by docs/package-lock.json.
docs/node_modules/.package-lock.json: docs/package-lock.json
	npm ci --prefix docs --no-audit --no-fund

# Pages are frozen (`freeze: auto` in docs/_quarto.yml): a page re-executes only
# when its source changed; the others reuse their outputs in docs/_freeze/.
docs: docs-reference docs/node_modules/.package-lock.json
	$(QUARTO) render docs
	$(UV) --group docs python docs/llms_txt.py

# Drops the frozen outputs, so every page re-executes (milestone ends).
docs-full:
	rm -rf docs/_freeze
	$(MAKE) docs

# Live preview with reload, at http://localhost:$(PORT).
docs-serve: docs-reference docs/node_modules/.package-lock.json
	$(QUARTO) preview docs --port $(PORT)

clean:
	rm -rf docs/_site docs/reference docs/objects.json docs/.quarto docs/node_modules .pytest_cache .ruff_cache
