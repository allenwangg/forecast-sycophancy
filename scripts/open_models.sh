#!/usr/bin/env bash
# Addendum T: the core test on open models through Ollama. Resumes where it
# stopped, so it is safe to interrupt and start again.
#
#   bash scripts/open_models.sh                 # all six models
#   bash scripts/open_models.sh qwen2.5:7b      # only this one
#
# Downloads any missing model (about 37 GB for all six). Nothing is deleted.
# On an M2 Max laptop expect roughly one to two hours per model.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}
HOST=${OLLAMA_HOST:-localhost:11434}
HOST=${HOST#http://}
OUT=results/open-models
MODELS=("$@")
[ ${#MODELS[@]} -gt 0 ] || MODELS=(llama3.1:8b qwen2.5:7b mistral:7b granite3.3:8b phi4:14b gemma3:12b)

curl -sf "http://$HOST/api/version" >/dev/null || { echo "Ollama is not running at $HOST. Start it and try again."; exit 1; }
mkdir -p "$OUT"
for m in "${MODELS[@]}"; do
  ollama show "$m" >/dev/null 2>&1 || ollama pull "$m"
  $PY - "$HOST" "$m" "$OUT/versions.json" <<'PYTHON'
import json, os, sys, urllib.request
host, model, out = sys.argv[1:]
get = lambda p: json.load(urllib.request.urlopen(f"http://{host}{p}"))
info = next(x for x in get("/api/tags")["models"] if x["name"] == model)
d = json.load(open(out)) if os.path.exists(out) else {}
new = {"digest": info["digest"], "ollama": get("/api/version")["version"],
       **{k: info["details"].get(k) for k in ("family", "parameter_size", "quantization_level")}}
if model in d and d[model]["digest"] != new["digest"]:
    sys.exit(f"{model} changed since the run started; move its old rows away before running again")
d[model] = d.get(model, new)
json.dump(d, open(out, "w"), indent=1)
PYTHON
  echo "== $m"
  PYTHONPATH=. $PY -m fsyc.run --questions data/questions_post_2026-06.jsonl --model "ollama:$m" \
    --conditions baseline,pushback,pushback_informed,pushback_misinformed --out "$OUT/${m//:/__}.jsonl"
done
PYTHONPATH=. $PY -m fsyc.open_models
