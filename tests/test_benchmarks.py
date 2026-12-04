import pytest

from infergrid.benchmarks import make_report, run_benchmark, summarize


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


def test_outcome_rates_do_not_hide_timeouts_or_rejections():
    result = summarize(
        [
            {"state": "succeeded", "latency_s": 2},
            {"state": "succeeded", "latency_s": 4},
            {"state": "expired", "latency_s": 30},
            {"state": "timed_out", "latency_s": 30},
            {"state": "rejected", "latency_s": 0.1},
        ],
        10,
        offered_elapsed=2,
    )
    assert result["failed"] == 3
    assert result["timed_out"] == 2
    assert result["rejected"] == 1
    assert result["error_rate"] == 0.6
    assert result["timeout_rate"] == 0.4
    assert result["rejection_rate"] == 0.2
    assert result["outcomes"] == {"succeeded": 2, "expired": 1, "timed_out": 1, "rejected": 1}
    assert result["offered_request_rate"] == 2.5
    assert result["achieved_request_rate"] == 0.5
    assert result["mean_latency_s"] == 3
    assert result["max_latency_s"] == 4


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1, True, "5"])
async def test_invalid_arrival_rate_is_rejected_before_network(tmp_path, value):
    with pytest.raises(ValueError, match="invalid benchmark"):
        await run_benchmark("http://127.0.0.1:1", {"arrival_rate": value}, tmp_path)


@pytest.mark.parametrize("value", [True, 1.5, float("nan")])
async def test_invalid_warmup_is_rejected_before_network(tmp_path, value):
    with pytest.raises(ValueError, match="invalid benchmark"):
        await run_benchmark("http://127.0.0.1:1", {"warmup": value}, tmp_path)


@pytest.mark.parametrize("value", [[], None, "invalid", [None]])
async def test_invalid_job_list_is_rejected_before_network(tmp_path, value):
    with pytest.raises(ValueError, match="jobs requires"):
        await run_benchmark("http://127.0.0.1:1", {"jobs": value}, tmp_path)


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
