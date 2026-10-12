#!/usr/bin/env python3
from __future__ import annotations
import argparse
from utils.model_manifest import build
from utils.artifacts import write_json


def main():
    p=argparse.ArgumentParser(description="Hash model weights and tokenizers; no model loading or inference")
    p.add_argument("--output", required=True)
    p.add_argument("--model", action="append", required=True, metavar="ROLE=PATH")
    p.add_argument("--dtype", default="bf16")
    p.add_argument("--device-map", default="auto")
    p.add_argument("--metadata-only", action="store_true", help="Audit only; not accepted as a main-experiment lock")
    a=p.parse_args(); paths={}
    for spec in a.model:
        role,path=spec.split("=",1); paths[role]=path
    write_json(a.output, build(paths,dtype=a.dtype,device_map=a.device_map,include_weights=not a.metadata_only))
    print(a.output)


if __name__ == '__main__': main()
