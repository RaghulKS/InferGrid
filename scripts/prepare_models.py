"""Generate development artifacts; never download or deserialize pickle models."""

import argparse
import json

from infergrid.compression import prepare_models

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="artifacts")
    parser.add_argument("--reference-only", action="store_true")
    parser.add_argument("--repetitions", type=int, default=10)
    args = parser.parse_args()
    result = prepare_models(
        args.output, reference_only=args.reference_only, repetitions=args.repetitions
    )
    print(json.dumps(result, indent=2))
