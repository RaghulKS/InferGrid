import re
import tomllib
from pathlib import Path


def test_source_hash_exception_does_not_allow_credentials_or_other_paths():
    config = tomllib.loads((Path(__file__).parents[1] / ".gitleaks.toml").read_text())
    assert config["extend"]["useDefault"] is True
    rule = config["rules"][0]
    assert rule["id"] == "generic-api-key"
    allow = rule["allowlists"][0]
    assert allow["condition"] == "AND" and allow["regexTarget"] == "line"
    pattern = re.compile(allow["regexes"][0])
    digest = "0123456789abcdef" * 4
    assert pattern.fullmatch(f'  "src/infergrid/api.py": "{digest}",')
    assert pattern.fullmatch(f'  "tests/test_api_transport.py": "{digest}"')
    assert not pattern.fullmatch(f'  "api_key": "{digest}"')
    assert not pattern.fullmatch('  "src/infergrid/api.py": "credential-value"')
    assert re.fullmatch(allow["paths"][0], "benchmarks/results/source-manifest.json")
    assert not re.fullmatch(allow["paths"][0], "src/infergrid/api.py")
