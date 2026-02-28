#!/usr/bin/env python3
"""
Integration smoke-test for the Heatmap gRPC service.

Starts the server in a background thread, sends 50 synthetic frames,
calls GetAnalytics, and asserts the response is sane.

Run:
    python generate_proto.py          # compile proto first
    python test_heatmap_grpc.py
"""

from __future__ import annotations

import random
import sys
import threading
import time
from concurrent import futures

import grpc

import heatmap_pb2
import heatmap_pb2_grpc
from client import HeatmapClient
from server import HeatmapServicer

TEST_PORT  = 59052   # separate port so it doesn't clash with a running server
FIGHT      = "test_fight"
ROUND      = 99
N_FRAMES   = 50
FPS        = 30.0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _start_test_server() -> grpc.Server:
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
    heatmap_pb2_grpc.add_HeatmapServiceServicer_to_server(HeatmapServicer(), server)
    server.add_insecure_port(f"[::]:{TEST_PORT}")
    server.start()
    return server


def _dummy_bbox(seed_x: int, seed_y: int) -> list:
    x = seed_x + random.randint(-30, 30)
    y = seed_y + random.randint(-20, 20)
    return [x, y, x + 80, y + 300]


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------

def run_test():
    print("=" * 60)
    print("  Heatmap gRPC Smoke Test")
    print("=" * 60)

    # -- Start embedded server
    print(f"\n[1] Starting test server on port {TEST_PORT}…")
    server = _start_test_server()
    time.sleep(0.3)   # let server bind

    try:
        with HeatmapClient(port=TEST_PORT, timeout=5.0) as client:

            # -- Build round metadata
            ring_corners = [[23.4, 172.8], [883.2, 66.1], [1661.8, 166.4], [893.8, 844.8]]
            H_flat = [0.166, -0.215, 33.402, 0.173, 1.394, -245.022, -0.0001, 0.011, 1.0]
            metadata = HeatmapClient.build_metadata(
                fight=FIGHT, round=ROUND, fps=FPS, total_frames=N_FRAMES,
                ring_corners_img=ring_corners, homography_matrix=H_flat,
            )

            # -- Send frames
            print(f"[2] Sending {N_FRAMES} synthetic frames…")
            for i in range(N_FRAMES):
                red_frame  = HeatmapClient.build_fighter_frame(1, i, _dummy_bbox(600, 200))
                blue_frame = HeatmapClient.build_fighter_frame(2, i, _dummy_bbox(800, 200))
                resp = client.process_frame(metadata, red_frame, blue_frame)
                assert resp.success, f"ProcessFrame failed at frame {i}: {resp.message}"

            print(f"    ✓ All {N_FRAMES} frames accepted")

            # -- Get analytics
            print("[3] Fetching analytics…")
            analytics = client.get_analytics(FIGHT, ROUND)
            assert analytics.success, f"GetAnalytics failed: {analytics.message}"
            assert analytics.total_frames_processed == N_FRAMES, (
                f"Expected {N_FRAMES} frames, got {analytics.total_frames_processed}"
            )
            assert len(analytics.red_heatmap) == 25 * 25, "Heatmap size mismatch"
            assert sum(analytics.red_heatmap) > 0,  "Red heatmap is all zeros"
            assert sum(analytics.blue_heatmap) > 0, "Blue heatmap is all zeros"
            assert len(analytics.red_zone_control) == 9,  "Zone control size mismatch"
            assert analytics.red_stats.total_distance >= 0
            assert analytics.blue_stats.total_distance >= 0
            print(f"    ✓ Analytics valid — red dominant zone: '{analytics.red_stats.dominant_zone}'")
            print(f"    ✓ Red  pressure={analytics.red_stats.pressure_pct:.1f}%  retreat={analytics.red_stats.retreat_pct:.1f}%")
            print(f"    ✓ Blue pressure={analytics.blue_stats.pressure_pct:.1f}%  retreat={analytics.blue_stats.retreat_pct:.1f}%")

            # -- Reset round
            print("[4] Resetting round…")
            reset = client.reset_round(FIGHT, ROUND)
            assert reset.success, f"ResetRound failed: {reset.message}"
            print("    ✓ Round reset OK")

            # -- Confirm data cleared
            print("[5] Confirming data cleared after reset…")
            empty = client.get_analytics(FIGHT, ROUND)
            assert not empty.success, "Expected NOT_FOUND after reset"
            print("    ✓ GetAnalytics correctly returned NOT_FOUND")

    finally:
        server.stop(grace=1)

    print("\n" + "=" * 60)
    print("  ALL TESTS PASSED ✓")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    run_test()
