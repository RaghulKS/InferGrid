from infergrid.benchmarks import make_report, summarize


def test_statistics_count_failures_and_preserve_uncertain_tails():
    result = summarize(
        [
            {"state": "succeeded", "latency_s": 1},
            {"state": "succeeded", "latency_s": 3},
            {"state": "failed", "latency_s": 100},
        ],
        4,
    )
    assert result["throughput_rps"] == 0.5
    assert result["failed"] == 1
    assert result["latency_s"]["50"] == 2
    assert result["tail_estimate_warning"]
    assert summarize([], 1)["latency_s"]["99"] is None


def test_report_escapes_labels(tmp_path):
    import json

    directory = tmp_path / "amp&"
    directory.mkdir()
    data = {
        "config": {"concurrency": "<script>"},
        "summary": summarize([{"state": "succeeded", "latency_s": 1}], 1),
    }
    (directory / "summary.json").write_text(json.dumps(data))
    make_report(tmp_path, tmp_path / "report.html")
    output = (tmp_path / "report.html").read_text()
    assert "&lt;script&gt;" in output and "<script>" not in output
