#!/usr/bin/env python3
"""
Compile heatmap.proto -> heatmap_pb2.py + heatmap_pb2_grpc.py

Run once before starting the server or client:
    python generate_proto.py
"""

import subprocess
import sys
from pathlib import Path

PROTO_FILE = "heatmap.proto"
OUT_DIR    = "."


def main():
    here = Path(__file__).parent.resolve()
    proto = here / PROTO_FILE

    if not proto.exists():
        print(f"ERROR: {PROTO_FILE} not found in {here}", file=sys.stderr)
        sys.exit(1)

    cmd = [
        sys.executable, "-m", "grpc_tools.protoc",
        f"-I{here}",
        f"--python_out={here / OUT_DIR}",
        f"--grpc_python_out={here / OUT_DIR}",
        str(proto),
    ]

    print("Running:", " ".join(cmd))
    result = subprocess.run(cmd)

    if result.returncode != 0:
        print("Proto compilation FAILED.", file=sys.stderr)
        sys.exit(result.returncode)

    print("Done — heatmap_pb2.py and heatmap_pb2_grpc.py generated.")


if __name__ == "__main__":
    main()
