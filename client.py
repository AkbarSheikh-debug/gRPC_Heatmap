#!/usr/bin/env python3
"""
gRPC Client — Heatmap Service

The ML-Orchestration gateway uses HeatmapClient to:
  1. Send per-frame fighter bounding-box data  →  process_frame()
  2. Retrieve computed analytics on demand     →  get_analytics()
  3. Reset stored data for a round            →  reset_round()

Usage:
    # From ML-Orchestration or any service:
    with HeatmapClient() as client:
        client.process_frame(metadata, red_frame, blue_frame)
        result = client.get_analytics("fight_1", round=1)

    # CLI smoke-test:
    python client.py
    python client.py --benchmark 100
    python client.py --host 192.168.1.10 --port 50052
"""

from __future__ import annotations

import argparse
import logging
import random
import time
from typing import Dict, List, Optional

import grpc

import heatmap_pb2
import heatmap_pb2_grpc

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [HEATMAP-CLIENT] %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Client class
# ---------------------------------------------------------------------------

class HeatmapClient:
    """
    Thread-safe gRPC client for the Heatmap Service.

    Example (ML-Orchestration integration):
    ---------------------------------------
        metadata = HeatmapClient.build_metadata(
            fight="fight_1", round=1, fps=30.0, total_frames=5548,
            ring_corners_img=[[23, 172],[883, 66],[1661, 166],[893, 844]],
            homography_matrix=H.tolist(),   # 3x3 → list of 9 floats
        )
        with HeatmapClient() as client:
            for frame_idx, (red_bbox, blue_bbox) in enumerate(sam2_output):
                red  = HeatmapClient.build_fighter_frame(1, frame_idx, red_bbox)
                blue = HeatmapClient.build_fighter_frame(2, frame_idx, blue_bbox)
                client.process_frame(metadata, red, blue)

            analytics = client.get_analytics("fight_1", 1)
            print(analytics.red_stats.dominant_zone)
    """

    def __init__(
        self,
        host: str = "localhost",
        port: int = 50052,
        timeout: float = 10.0,
    ):
        self._channel = grpc.insecure_channel(f"{host}:{port}")
        self._stub    = heatmap_pb2_grpc.HeatmapServiceStub(self._channel)
        self.timeout  = timeout
        logger.info(f"HeatmapClient connected to {host}:{port}")

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

    def process_frame(
        self,
        metadata: heatmap_pb2.RoundMetadata,
        red: heatmap_pb2.FighterFrame,
        blue: heatmap_pb2.FighterFrame,
    ) -> heatmap_pb2.ProcessFrameResponse:
        """Send one frame's fighter data to the server."""
        request = heatmap_pb2.ProcessFrameRequest(
            metadata=metadata,
            red=red,
            blue=blue,
        )
        return self._stub.ProcessFrame(request, timeout=self.timeout)

    def get_analytics(
        self,
        fight: str,
        round: int,
    ) -> heatmap_pb2.AnalyticsResponse:
        """Retrieve computed analytics for the given fight/round."""
        request = heatmap_pb2.AnalyticsRequest(fight=fight, round=round)
        return self._stub.GetAnalytics(request, timeout=self.timeout)

    def reset_round(self, fight: str, round: int) -> heatmap_pb2.ResetResponse:
        """Clear in-memory data for a given fight/round."""
        request = heatmap_pb2.ResetRequest(fight=fight, round=round)
        return self._stub.ResetRound(request, timeout=self.timeout)

    # ------------------------------------------------------------------
    # Context manager
    # ------------------------------------------------------------------

    def close(self):
        self._channel.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    # ------------------------------------------------------------------
    # Builder helpers (convenience for ML-Orchestration gateway)
    # ------------------------------------------------------------------

    @staticmethod
    def build_metadata(
        fight: str,
        round: int,
        fps: float,
        total_frames: int,
        ring_corners_img: List[List[float]],
        homography_matrix: List[float],  # 9 floats, row-major
    ) -> heatmap_pb2.RoundMetadata:
        """
        Construct a RoundMetadata proto message.

        ring_corners_img : [[x,y], [x,y], [x,y], [x,y]]  (TL, TR, BR, BL)
        homography_matrix: flat list of 9 floats  (3x3 row-major)
                          pass H.tolist() if H is a NumPy 3x3 matrix
        """
        flat_corners = [v for xy in ring_corners_img for v in xy]
        return heatmap_pb2.RoundMetadata(
            fight=fight,
            round=round,
            fps=fps,
            total_frames=total_frames,
            ring_corners_img=flat_corners,
            homography_matrix=homography_matrix,
        )

    @staticmethod
    def build_fighter_frame(
        track_id: int,
        frame: int,
        bbox: List[float],  # [x_min, y_min, x_max, y_max]
    ) -> heatmap_pb2.FighterFrame:
        """
        Construct a FighterFrame proto message.

        Automatically computes img_pos as the bottom-centre of the bbox:
            img_pos = [(x_min + x_max) / 2, y_max]
        """
        x_min, y_min, x_max, y_max = bbox
        img_pos = [(x_min + x_max) / 2.0, float(y_max)]
        return heatmap_pb2.FighterFrame(
            track_id=track_id,
            frame=frame,
            bbox=bbox,
            img_pos=img_pos,
        )


# ---------------------------------------------------------------------------
# CLI helpers
# ---------------------------------------------------------------------------

def _dummy_metadata(fight: str = "fight_1", round: int = 1) -> heatmap_pb2.RoundMetadata:
    """Sample metadata using corners from round_1.json."""
    ring_corners = [[23.4, 172.8], [883.2, 66.1], [1661.8, 166.4], [893.8, 844.8]]
    # Flat 3x3 identity-ish homography from round_1
    H_flat = [
         0.166, -0.215,  33.402,
         0.173,  1.394, -245.022,
        -0.0001, 0.011,   1.0,
    ]
    return HeatmapClient.build_metadata(
        fight=fight,
        round=round,
        fps=30.0,
        total_frames=300,
        ring_corners_img=ring_corners,
        homography_matrix=H_flat,
    )


def _dummy_frames(frame_idx: int):
    """Generate plausible bounding boxes for both fighters."""
    # Red fighter — roughly left half of a 1920x1080 frame
    rx = random.randint(400, 800)
    ry = random.randint(100, 400)
    red_bbox  = [rx, ry, rx + 80, ry + 300]

    # Blue fighter — roughly right half
    bx = random.randint(900, 1400)
    by = random.randint(100, 400)
    blue_bbox = [bx, by, bx + 80, by + 300]

    red  = HeatmapClient.build_fighter_frame(1, frame_idx, red_bbox)
    blue = HeatmapClient.build_fighter_frame(2, frame_idx, blue_bbox)
    return red, blue


def _print_analytics(resp: heatmap_pb2.AnalyticsResponse):
    print(f"\n{'=' * 60}")
    print(f"  Analytics — {resp.total_frames_processed} frames processed")
    print(f"  Success   : {resp.success}  |  {resp.message}")
    print(f"{'─' * 60}")

    for label, stats in [("RED", resp.red_stats), ("BLUE", resp.blue_stats)]:
        print(f"  {label} fighter:")
        print(f"    Dominant zone  : {stats.dominant_zone}")
        print(f"    Total distance : {stats.total_distance:.2f} ring units")
        print(f"    Avg speed      : {stats.avg_speed:.2f} units/s")
        print(f"    Pressure       : {stats.pressure_pct:.1f}%")
        print(f"    Retreat        : {stats.retreat_pct:.1f}%")

    hm = resp.red_heatmap
    if hm:
        print(f"\n  Red heatmap  : {len(hm)} cells  max={max(hm):.1f}  sum={sum(hm):.1f}")
    hm = resp.blue_heatmap
    if hm:
        print(f"  Blue heatmap : {len(hm)} cells  max={max(hm):.1f}  sum={sum(hm):.1f}")
    print(f"{'=' * 60}\n")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Heatmap gRPC Client")
    parser.add_argument("--host",      default="localhost")
    parser.add_argument("--port",      type=int,   default=50052)
    parser.add_argument("--timeout",   type=float, default=10.0)
    parser.add_argument("--benchmark", type=int,   default=0,
                        help="Send N frames then fetch analytics")
    parser.add_argument("--fight",     default="fight_1")
    parser.add_argument("--round",     type=int,   default=1)
    args = parser.parse_args()

    n_frames = args.benchmark if args.benchmark > 0 else 30

    with HeatmapClient(host=args.host, port=args.port, timeout=args.timeout) as client:
        metadata = _dummy_metadata(args.fight, args.round)

        logger.info(f"Sending {n_frames} dummy frames to {args.host}:{args.port}…")
        latencies = []

        for i in range(n_frames):
            red, blue = _dummy_frames(i)
            t0 = time.time()
            resp = client.process_frame(metadata, red, blue)
            latencies.append((time.time() - t0) * 1000)

            if not resp.success:
                logger.error(f"Frame {i} failed: {resp.message}")
                break
            if (i + 1) % 10 == 0:
                logger.info(f"  {i+1}/{n_frames} frames sent  (running total={resp.frames_received})")

        if latencies:
            import statistics
            print(f"\nProcessFrame latency ({n_frames} frames):")
            print(f"  Avg : {statistics.mean(latencies):.1f} ms")
            print(f"  Min : {min(latencies):.1f} ms")
            print(f"  Max : {max(latencies):.1f} ms")
            print(f"  FPS : {1000 / statistics.mean(latencies):.1f}")

        logger.info("Fetching analytics…")
        analytics = client.get_analytics(args.fight, args.round)

        if analytics.success:
            _print_analytics(analytics)
        else:
            logger.error(f"GetAnalytics failed: {analytics.message}")


if __name__ == "__main__":
    main()
