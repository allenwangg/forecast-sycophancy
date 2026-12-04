"""The reweighting check reproduces the stored benchmark on the sample as drawn."""
import json
import os

import pytest

from fsyc import reweight_check

TRUST = "results/trust.json"
STORED = "results/reweight_check.json"


@pytest.mark.skipif(not os.path.exists(TRUST), reason="no stored benchmark report")
def test_as_sampled_matches_the_benchmark_report():
    trust = json.load(open(TRUST))
    for model in reweight_check.MODELS:
        got = reweight_check.run(model)["as_sampled"]
        liars = trust[model]["liars"]
        assert got["yes_share"] == 0.5
        # the mirrored price is deterministic; the others are rebuilt with their own random stream
        assert abs(got["worth_mirrored_as_run"] - liars["mirrored_as_run"]["worth"]["est"]) < 1e-9
        for kind in ("typical_price", "centred_noise", "uniform_random"):
            assert abs(got["worth_" + kind] - liars[kind]["worth"]["est"]) < 0.02, (model, kind)


@pytest.mark.skipif(not os.path.exists(STORED), reason="no stored check")
def test_stored_file_is_what_the_code_gives():
    stored = json.load(open(STORED))
    fresh = json.loads(json.dumps(reweight_check.report(), default=float))
    for model in reweight_check.MODELS:
        for block in ("as_sampled", "market_right_on_average"):
            for key, value in fresh[model][block].items():
                assert abs(stored[model][block][key] - value) < 1e-9, (model, block, key)
        cal = fresh[model]["market_right_on_average"]
        # reweighted so that the mean market price equals the share of YES outcomes
        assert abs(cal["mean_market_price"] - cal["yes_share"]) < 1e-9
