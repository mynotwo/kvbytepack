import json
import subprocess
import sys

from kvbytepack.cli import main


def test_cli_audit_demo_and_ci_exit_codes(capsys):
    assert main(["audit", "--demo", "--format", "json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["total_requests"] == 10
    assert out["observed_hit_rate"] == 0.0

    # CI gates fail with exit code 2 on demo trace
    assert main(["audit", "--demo", "--fail-on-breaks"]) == 2
    capsys.readouterr()
    assert main(["audit", "--demo", "--fail-under-hit-rate", "0.5"]) == 2
    capsys.readouterr()


def test_cli_fix_and_roi(tmp_path, capsys):
    out_file = tmp_path / "fixed.jsonl"
    assert main(["fix", "--demo", "-o", str(out_file), "--verify", "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["requests_modified"] == 10
    assert payload["after"]["observed_hit_rate"] > 0.85
    assert out_file.exists()

    assert main(["roi", "--model", "qwen2.5-72b", "--tier", "s3", "--format", "json"]) == 0
    roi_payload = json.loads(capsys.readouterr().out)
    assert roi_payload["verdict"] == "USE_GPU_KVPACK"


def test_python_m_kvbytepack_preserves_original_smoke_output():
    res = subprocess.run(
        [sys.executable, "-m", "kvbytepack"],
        check=True,
        capture_output=True,
        text=True,
    )
    data = json.loads(res.stdout)
    assert data == {
        "byte_exact": True,
        "checks": 8,
        "fixture": "synthetic-16bit-patterns-v1",
        "gpu": False,
        "model_weights": False,
        "sha256": "f097ddb619e8f3f09aae9f836e858bff1e948b647a9a6c2075526e1cb2a412b3",
    }
