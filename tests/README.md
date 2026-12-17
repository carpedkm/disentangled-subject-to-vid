# Running the tests

After installing the project dependencies, run the following command from the repository root.

```bash
python -m unittest discover -s tests -v
```

These offline tests exercise launcher routing, bundled inputs, checksum checks, data loading, and one-block CPU models for forward and backward passes. They require no checkpoints or GPU.
