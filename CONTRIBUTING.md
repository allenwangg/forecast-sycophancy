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

## A first contribution

Choose a real defect or an experiment that is independently useful:

1. Verify the offline demo from an installed wheel, not from the source checkout.
2. Open a reproducible bug report including your Python version, command,
   expected result, observed result and minimal synthetic input.
3. For a model result, use a new output path, record the exact served model,
   question fingerprint, inference settings and date, and report missing
   conditions and unreadable probabilities. Do not include private prompts,
   API keys or personal records. A simulation is not a model result.
4. Add a focused regression test and keep the original evidence unchanged.

No payment, stars, reciprocal reviews, or contribution quotas are expected.
Contributions are evaluated on usefulness, provenance, and reproducibility.
