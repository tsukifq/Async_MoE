"""Exercise the production launcher on a real checkpoint or its first layer."""
import json
import os
import signal
import subprocess
import time
import urllib.request
from pathlib import Path

root = Path("/work")
checkpoint = Path("/model")
full_model = os.getenv("FULL_MODEL") == "1"
if full_model:
    memory = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True)
    if min(map(int, memory.splitlines())) < 80 * 1024:
        raise RuntimeError("full checkpoint smoke requires at least 80 GiB free on every selected GPU")
    model = checkpoint
else:
    model = root / "cache/service-model"
    model.mkdir(exist_ok=True, parents=True)
    config = json.loads((checkpoint / "config.json").read_text())
    config.update(num_hidden_layers=1, num_hash_layers=1, num_nextn_predict_layers=0,
                  compress_ratios=[config["compress_ratios"][0]])
    (model / "config.json").write_text(json.dumps(config))
    index = json.loads((checkpoint / "model.safetensors.index.json").read_text())
    weights = {k: v for k, v in index["weight_map"].items() if k.startswith("layers.0.")
               or not k.startswith(("layers.", "mtp."))}
    links = set(weights.values()) | {"tokenizer.json", "tokenizer_config.json", "generation_config.json"}
    for name in links:
        path = model / name
        if not path.is_symlink():
            path.symlink_to(checkpoint / name)
    index["weight_map"] = weights
    index["metadata"] = {"total_size": sum((model / name).stat().st_size for name in set(weights.values()))}
    (model / "model.safetensors.index.json").write_text(json.dumps(index))
ranks = int(os.getenv("RANKS", "4"))
baseline = os.getenv("BASELINE") == "1"
env = os.environ | dict(HOME="/work/cache/home", XDG_CACHE_HOME="/work/cache/home/.cache",
                       H20_PORT="29954", H20_MODEL_PATH=str(model), H20_CONTEXT_LENGTH="2048",
                       H20_MAX_TOTAL_TOKENS="32768", H20_CHUNKED_PREFILL_SIZE=str(512 * ranks),
                       H20_MAX_RUNNING_REQUESTS=str(ranks), SGLANG_DEEPEP_V2_NUM_MAX_DISPATCH_TOKENS_PER_RANK="512",
                       HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONUNBUFFERED="1")
if full_model:
    env["SGLANG_DEEPEP_V2_NUM_MAX_DISPATCH_TOKENS_PER_RANK"] = "4096"
    env["H20_CHUNKED_PREFILL_SIZE"] = str(4096 * ranks)
if ranks == 8 and not full_model:
    # The one-layer fixture fits the smallest rank on this shared node.
    env["SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK"] = "0"
url = "http://127.0.0.1:29954"
release = Path("/legacy") if baseline else root / f"ep{ranks}"
if baseline:
    env["HOME"] = "/work/cache/legacy-home"
    env["XDG_CACHE_HOME"] = env["HOME"] + "/.cache"
    if not full_model:
        # The 2.1 launcher hardcodes 4096. Match the candidate's 512-row smoke geometry.
        fixture = root / f"cache/legacy-launch-ep{ranks}"
        fixture.mkdir(exist_ok=True)
        for name in ("h20.env", "DeepEP", "python"):
            if not (fixture / name).is_symlink():
                (fixture / name).symlink_to(release / name)
        source = (release / "launch.sh").read_text()
        fixed = "export SGLANG_DEEPEP_V2_NUM_MAX_DISPATCH_TOKENS_PER_RANK=4096"
        assert source.count(fixed) == 1
        (fixture / "launch.sh").write_text(source.replace(fixed, fixed.replace("4096", "512")))
        release = fixture
proc = subprocess.Popen(["bash", str(release / "launch.sh"), "async"], env=env, start_new_session=True)
try:
    until = time.monotonic() + 900
    while time.monotonic() < until:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited with {proc.returncode}")
        try:
            with urllib.request.urlopen(url + "/model_info", timeout=2) as response:
                if response.status == 200:
                    break
        except OSError:
            time.sleep(2)
    else:
        raise TimeoutError("server startup")
    body = {"input_ids": [101 + i % 173 for i in range(320)], "sampling_params": {
        "temperature": 0, "max_new_tokens": 3, "ignore_eos": True}, "return_logprob": True}
    req = urllib.request.Request(url + "/generate", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900 if full_model else 300) as response:
        result = json.load(response)
    assert result["meta_info"]["completion_tokens"] == 3
    assert len(result["output_ids"]) == 3
    label = "full" if full_model else "service"
    if baseline:
        label = "legacy-" + label
    (root / f"validation/{label}-ep{ranks}.json").write_text(json.dumps(result, indent=2))
    print(f"{ranks}-rank generate passed: {result['output_ids']}", flush=True)
finally:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
