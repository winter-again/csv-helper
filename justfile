@_:
    just --list

build:
    uv build

test:
    uv run pytest tests -vv
