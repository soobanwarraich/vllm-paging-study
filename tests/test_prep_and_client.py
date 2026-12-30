import asyncio, json, os, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import prep_workloads as P


def test_sharegpt_and_alpaca_parsing_and_filters():
    sg = [{"conversations": [{"from": "human", "value": "a b c d e"}, {"from": "gpt", "value": "x y z w v u"}]},
          {"conversations": [{"from": "gpt", "value": "no human first"}]},
          {"conversations": [{"from": "human", "value": "too short"}, {"from": "gpt", "value": "ok ok ok ok"}]}]
    pairs = list(P.sharegpt_pairs(sg))
    assert pairs[0] == ("a b c d e", "x y z w v u") and len(pairs) == 2
    tok = lambda s: s.split()
    pool = P.build_pool(pairs, tok, tok)
    assert len(pool) == 1 and pool[0]["prompt_len"] == 5 and pool[0]["output_len"] == 6   # 2-token prompt dropped
    al = list(P.alpaca_pairs([{"instruction": "do it", "input": "now", "output": "done"}]))
    assert al == [("do it\nnow", "done")]
    # length cap
    long = [("w " * 1500, "o " * 10)]
    assert P.build_pool(long, tok, tok) == []


def test_client_against_mock_server(tmp_path):
    pool = tmp_path / "pool.jsonl"
    pool.write_text("\n".join(json.dumps({"prompt_ids": [1, 2, 3], "prompt_len": 3, "output_len": n}) for n in (20, 40, 60)))
    root = os.path.dirname(os.path.dirname(__file__))
    srv = subprocess.Popen([sys.executable, f"{root}/gpu/mock_server.py", "--port", "18765", "--per-token", "0.002"])
    try:
        time.sleep(1.5)
        out = tmp_path / "o.csv"
        r = subprocess.run([sys.executable, f"{root}/gpu/client_poisson.py", "--pool", str(pool), "--rate", "10",
                            "--duration", "3", "--drain", "10", "--port", "18765", "--out", str(out)],
                           capture_output=True, text=True, timeout=60)
        assert r.returncode == 0, r.stderr
        summ = json.loads(r.stdout[: r.stdout.rindex("}") + 1])
        assert summ["finished"] == summ["requests"] > 10 and summ["wrong_completion_token_count"] == 0
        # mean service time of (20,40,60) tokens at 2 ms/token = 80 ms -> 2 ms/token normalized, plus small overhead
        assert 0.002 <= summ["mean_norm_latency_s_per_token"] < 0.02
        assert len(out.read_text().splitlines()) == summ["requests"] + 1
    finally:
        srv.kill()
