"""Thin CLI entrypoint forwarding to `mlx_gnm.mocap.cli:main`."""

from mlx_gnm.mocap.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
