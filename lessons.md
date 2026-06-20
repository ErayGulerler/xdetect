# Lessons: fixes and gotchas

For every bug, install problem, API quirk, or wrong assumption, add an entry with:
symptom, root cause, fix applied, and how to avoid it next time.

## 2026-06-20 uv not preinstalled in WSL2

- Symptom: `uv: command not found` in the WSL2 Ubuntu shell.
- Root cause: uv is not part of the base Ubuntu image and was never installed.
- Fix: installed via the official script (astral.sh/uv/install.sh) into ~/.local/bin.
- Avoid next time: assume a clean dev box; bootstrap uv before any uv commands.
