# Lessons: fixes and gotchas

For every bug, install problem, API quirk, or wrong assumption, add an entry with:
symptom, root cause, fix applied, and how to avoid it next time.

## 2026-06-20 uv not preinstalled in WSL2

- Symptom: `uv: command not found` in the WSL2 Ubuntu shell.
- Root cause: uv is not part of the base Ubuntu image and was never installed.
- Fix: installed via the official script (astral.sh/uv/install.sh) into ~/.local/bin.
- Avoid next time: assume a clean dev box; bootstrap uv before any uv commands.

## 2026-06-20 scripts package not importable when running a script directly

- Symptom: `ModuleNotFoundError: No module named 'scripts'` when running
  `python scripts/run.py` or a helper, even though pytest imported it fine.
- Root cause: running `python path/to/file.py` puts that file's folder on
  sys.path[0], not the repo root, so the top level `scripts` package is invisible.
  pytest works because pyproject sets pythonpath = ["src", "."].
- Fix: detector.py imports reference_x_contour with a fallback that inserts the
  repo root (Path(__file__).parents[2]) on sys.path. Helper scripts do the same.
- Avoid next time: run modules with `python -m scripts.run`, or add the repo root
  to sys.path explicitly in any script that imports the scripts package.
