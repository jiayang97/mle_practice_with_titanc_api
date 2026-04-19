"""Simulate a client calling the Titanic prediction API.

Usage:
    python client.py                      # run all sample passengers
    python client.py --url http://...     # hit a different host
"""
from __future__ import annotations

import argparse
import json
import sys

import httpx

SAMPLES = [
    {
        "label": "3rd-class adult male (Jack-like)",
        "payload": {
            "pclass": 3,
            "sex": "male",
            "age": 22,
            "sibsp": 1,
            "parch": 0,
            "fare": 7.25,
            "embarked": "S",
        },
    },
    {
        "label": "1st-class young female (Rose-like)",
        "payload": {
            "pclass": 1,
            "sex": "female",
            "age": 17,
            "sibsp": 1,
            "parch": 2,
            "fare": 120.0,
            "embarked": "C",
        },
    },
    {
        "label": "2nd-class child",
        "payload": {
            "pclass": 2,
            "sex": "female",
            "age": 6,
            "sibsp": 0,
            "parch": 1,
            "fare": 30.0,
            "embarked": "S",
        },
    },
    {
        "label": "Elderly 1st-class male",
        "payload": {
            "pclass": 1,
            "sex": "male",
            "age": 70,
            "sibsp": 0,
            "parch": 0,
            "fare": 50.0,
            "embarked": "S",
        },
    },
]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8000")
    args = parser.parse_args()

    with httpx.Client(base_url=args.url, timeout=5.0) as client:
        health = client.get("/health")
        print(f"GET /health -> {health.status_code} {health.json()}")
        print("-" * 60)

        for sample in SAMPLES:
            r = client.post("/predict", json=sample["payload"])
            r.raise_for_status()
            body = r.json()
            verdict = "SURVIVED" if body["survived"] == 1 else "DIED"
            print(f"{sample['label']}")
            print(f"  input:  {json.dumps(sample['payload'])}")
            print(f"  output: {verdict} (p={body['probability']:.3f})")
            print()

    return 0


if __name__ == "__main__":
    sys.exit(main())
