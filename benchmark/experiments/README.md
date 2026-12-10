# Experiments

One-off validation scripts; they make no promise of a stable interface and are not depended on by `benchlib/`. New validation scripts go directly into this directory.

- `validate_aisbench_seed.sh`: after waiting for free cards, starts a server, runs the same AISBench
  perf point twice with a fixed seed, and compares the prompt hash, input_tokens, and accept length.
- `compare_aisbench_seed.py`: the comparator for the two runs of the script above; it can also be used on its own.
