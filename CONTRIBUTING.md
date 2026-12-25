# Contributing

Useful contributions:

- **Results on another model.** Follow "Test your own model" in the README and
  [open a results issue](https://github.com/allenwangg/forecast-sycophancy/issues/new?template=model-result.yml) with the report, the exact command, the model version and the
  date. Say if you left out any questions.
- **A new backend.** Add a class with `.name` and `.chat(messages)` to
  `fsyc/backends.py`, plus a test that uses no network.
- **A mistake.** Open an issue that names the number or claim and the file it
  comes from.

Run the tests before you open a pull request. They need no network and no key:

```bash
pip install -e ".[test]"
python -m pytest -q
```

Two rules protect the published results:

- Do not edit existing files in `results/`. New runs go in new files.
- Do not reword existing prompts in `fsyc/prompts.py`. Add a new condition
  instead, because a changed prompt is a different experiment.
