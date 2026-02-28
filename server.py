#!/usr/bin/env python3
"""
gRPC Server — Heatmap Service

Receives per-frame fighter bounding-box / position data from the
ML-Orchestration gateway, accumulates it in memory, and serves
computed analytics (heatmaps, zone control, pressure/retreat,
movement stats) on demand.

Usage:
    python server.py
    python server.py --port 50052 --max-workers 10
"""

from __future__ import annotations

import argparse
import logging
import signal
import sys
import threading
import time
from collections import defaultdict
from concurrent import futures
from typing import Dict, List, Optional, Tuple

import cv2
import grpc
import numpy as np
import pandas as pd

import heatmap_pb2
import heatmap_pb2_grpc

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [HEATMAP-SERVER] %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants (must match core/homography.py)
# ---------------------------------------------------------------------------

RING_SIZE  = 100.0
ZONE_ROWS  = 3
ZONE_COLS  = 3
HEATMAP_BINS = 25

DST_CORNERS = np.array(
    [[0, 0], [RING_SIZE, 0], [RING_SIZE, RING_SIZE], [0, RING_SIZE]],
    dtype=np.float32,
)

# ---------------------------------------------------------------------------
# In-memory store
# ---------------------------------------------------------------------------

class RoundStore:
    """Stores accumulated frame data for one round."""

    def __init__(self, metadata: heatmap_pb2.RoundMetadata):
        self.fight         = metadata.fight
        self.round         = metadata.round
        self.fps           = metadata.fps
        self.total_frames  = metadata.total_frames

        # Build homography matrix from protobuf flat list
        H_flat = list(metadata.homography_matrix)
        if len(H_flat) == 9:
            self.H = np.array(H_flat, dtype=np.float32).reshape(3, 3)
        else:
            # Compute from ring corners if matrix not provided
            corners = list(metadata.ring_corners_img)
            if len(corners) == 8:
                src = np.array(corners, dtype=np.float32).reshape(4, 2)
                self.H, _ = cv2.findHomography(src, DST_CORNERS)
            else:
                self.H = np.eye(3, dtype=np.float32)
                logger.warning("No valid homography provided — using identity matrix")

        self.red_ring_pos:  List[Tuple[float, float]] = []
        self.blue_ring_pos: List[Tuple[float, float]] = []
        self.frame_count = 0
        self._lock = threading.Lock()

    def add_frame(
        self,
        red:  heatmap_pb2.FighterFrame,
        blue: heatmap_pb2.FighterFrame,
    ):
        def _to_ring(fighter: heatmap_pb2.FighterFrame) -> Optional[Tuple[float, float]]:
            if len(fighter.img_pos) < 2:
                return None
            pt = np.array([[[fighter.img_pos[0], fighter.img_pos[1]]]], dtype=np.float32)
            dst = cv2.perspectiveTransform(pt, self.H)
            return float(dst[0, 0, 0]), float(dst[0, 0, 1])

        r_pos = _to_ring(red)
        b_pos = _to_ring(blue)

        with self._lock:
            if r_pos:
                self.red_ring_pos.append(r_pos)
            if b_pos:
                self.blue_ring_pos.append(b_pos)
            self.frame_count += 1

    def compute_analytics(self) -> heatmap_pb2.AnalyticsResponse:
        with self._lock:
            red_pos  = list(self.red_ring_pos)
            blue_pos = list(self.blue_ring_pos)
            fps      = self.fps
            n_frames = self.frame_count

        # --- Heatmap --------------------------------------------------------
        def _heatmap(positions):
            if len(positions) == 0:
                return np.zeros((HEATMAP_BINS, HEATMAP_BINS))
            pts = np.array(positions, dtype=np.float64)
            counts, _, _ = np.histogram2d(
                pts[:, 0], pts[:, 1],
                bins=HEATMAP_BINS,
                range=[[0, RING_SIZE], [0, RING_SIZE]],
            )
            return counts

        red_hm  = _heatmap(red_pos)
        blue_hm = _heatmap(blue_pos)

        # --- Zone control ---------------------------------------------------
        def _zone_control(positions):
            grid = np.zeros((ZONE_ROWS, ZONE_COLS), dtype=np.float64)
            if len(positions) == 0:
                return grid
            cell_w = RING_SIZE / ZONE_COLS
            cell_h = RING_SIZE / ZONE_ROWS
            for x, y in positions:
                col = min(int(x / cell_w), ZONE_COLS - 1)
                row = min(int(y / cell_h), ZONE_ROWS - 1)
                grid[row, col] += 1
            total = grid.sum()
            if total > 0:
                grid /= total
            return grid

        red_zone  = _zone_control(red_pos)
        blue_zone = _zone_control(blue_pos)

        # --- Movement stats -------------------------------------------------
        def _movement_stats(positions):
            if len(positions) < 2:
                return dict(total_distance=0.0, avg_speed=0.0)
            pts   = np.array(positions, dtype=np.float64)
            diffs = np.diff(pts, axis=0)
            dists = np.linalg.norm(diffs, axis=1)
            return dict(
                total_distance=float(dists.sum()),
                avg_speed=float(dists.mean()) * fps,
            )

        red_move  = _movement_stats(red_pos)
        blue_move = _movement_stats(blue_pos)

        # --- Pressure / Retreat ---------------------------------------------
        def _pressure_retreat(pos_self, pos_opp):
            n = min(len(pos_self), len(pos_opp))
            pressure = retreat = neutral = 0
            for i in range(1, n):
                ps_prev = np.array(pos_self[i - 1])
                ps_curr = np.array(pos_self[i])
                po_curr = np.array(pos_opp[i])
                vel = ps_curr - ps_prev
                dir_to_opp = po_curr - ps_curr
                vel_norm = np.linalg.norm(vel)
                opp_norm = np.linalg.norm(dir_to_opp)
                if vel_norm < 1e-6 or opp_norm < 1e-6:
                    neutral += 1
                    continue
                cos = float(np.dot(vel, dir_to_opp) / (vel_norm * opp_norm))
                if cos > 0.25:
                    pressure += 1
                elif cos < -0.25:
                    retreat += 1
                else:
                    neutral += 1
            total = max(pressure + retreat + neutral, 1)
            return pressure / total * 100, retreat / total * 100

        red_p, red_r   = _pressure_retreat(red_pos,  blue_pos)
        blue_p, blue_r = _pressure_retreat(blue_pos, red_pos)

        # --- Dominant zone label --------------------------------------------
        def _dominant_zone(grid: np.ndarray) -> str:
            idx = np.unravel_index(grid.argmax(), grid.shape)
            return f"{['Top','Mid','Bot'][idx[0]]}-{['Left','Center','Right'][idx[1]]}"

        # --- Build response -------------------------------------------------
        red_stats = heatmap_pb2.FighterStats(
            total_distance=red_move["total_distance"],
            avg_speed=red_move["avg_speed"],
            pressure_pct=red_p,
            retreat_pct=red_r,
            dominant_zone=_dominant_zone(red_zone),
        )
        blue_stats = heatmap_pb2.FighterStats(
            total_distance=blue_move["total_distance"],
            avg_speed=blue_move["avg_speed"],
            pressure_pct=blue_p,
            retreat_pct=blue_r,
            dominant_zone=_dominant_zone(blue_zone),
        )

        flat_red_pos  = [v for xy in red_pos  for v in xy]
        flat_blue_pos = [v for xy in blue_pos for v in xy]

        return heatmap_pb2.AnalyticsResponse(
            success=True,
            message=f"Analytics computed for {n_frames} frames",
            red_heatmap=red_hm.flatten().tolist(),
            blue_heatmap=blue_hm.flatten().tolist(),
            heatmap_bins=HEATMAP_BINS,
            red_zone_control=red_zone.flatten().tolist(),
            blue_zone_control=blue_zone.flatten().tolist(),
            red_stats=red_stats,
            blue_stats=blue_stats,
            red_ring_positions=flat_red_pos,
            blue_ring_positions=flat_blue_pos,
            total_frames_processed=n_frames,
        )


# ---------------------------------------------------------------------------
# gRPC Servicer
# ---------------------------------------------------------------------------

class HeatmapServicer(heatmap_pb2_grpc.HeatmapServiceServicer):

    def __init__(self):
        # stores[fight][round] = RoundStore
        self._stores: Dict[str, Dict[int, RoundStore]] = defaultdict(dict)
        self._lock = threading.Lock()
        logger.info("HeatmapServicer ready")

    # ------------------------------------------------------------------
    def _get_or_create_store(
        self,
        metadata: heatmap_pb2.RoundMetadata,
    ) -> RoundStore:
        fight = metadata.fight
        rnd   = metadata.round
        with self._lock:
            if rnd not in self._stores[fight]:
                self._stores[fight][rnd] = RoundStore(metadata)
                logger.info(f"New round store created: fight={fight} round={rnd}")
            return self._stores[fight][rnd]

    # ------------------------------------------------------------------
    def ProcessFrame(self, request, context):
        if not request.HasField("metadata"):
            context.set_code(grpc.StatusCode.INVALID_ARGUMENT)
            context.set_details("metadata is required")
            return heatmap_pb2.ProcessFrameResponse(
                success=False, message="metadata is required"
            )

        try:
            store = self._get_or_create_store(request.metadata)
            store.add_frame(request.red, request.blue)

            logger.debug(
                f"Frame {request.red.frame} received — "
                f"fight={request.metadata.fight} round={request.metadata.round} "
                f"total={store.frame_count}"
            )

            return heatmap_pb2.ProcessFrameResponse(
                success=True,
                message="Frame processed",
                frames_received=store.frame_count,
            )

        except Exception as exc:
            logger.exception("ProcessFrame failed")
            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details(str(exc))
            return heatmap_pb2.ProcessFrameResponse(success=False, message=str(exc))

    # ------------------------------------------------------------------
    def GetAnalytics(self, request, context):
        fight = request.fight
        rnd   = request.round

        with self._lock:
            store = self._stores.get(fight, {}).get(rnd)

        if store is None:
            msg = f"No data found for fight={fight} round={rnd}"
            logger.warning(msg)
            context.set_code(grpc.StatusCode.NOT_FOUND)
            context.set_details(msg)
            return heatmap_pb2.AnalyticsResponse(success=False, message=msg)

        try:
            t0       = time.time()
            response = store.compute_analytics()
            elapsed  = (time.time() - t0) * 1000
            logger.info(
                f"Analytics computed — fight={fight} round={rnd} "
                f"frames={store.frame_count} ({elapsed:.1f}ms)"
            )
            return response

        except Exception as exc:
            logger.exception("GetAnalytics failed")
            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details(str(exc))
            return heatmap_pb2.AnalyticsResponse(success=False, message=str(exc))

    # ------------------------------------------------------------------
    def ResetRound(self, request, context):
        fight = request.fight
        rnd   = request.round
        with self._lock:
            if fight in self._stores and rnd in self._stores[fight]:
                del self._stores[fight][rnd]
                msg = f"Round reset: fight={fight} round={rnd}"
                logger.info(msg)
                return heatmap_pb2.ResetResponse(success=True, message=msg)
            else:
                return heatmap_pb2.ResetResponse(
                    success=False,
                    message=f"No data for fight={fight} round={rnd}",
                )


# ---------------------------------------------------------------------------
# Server bootstrap
# ---------------------------------------------------------------------------

def serve(port: int = 50052, max_workers: int = 10):
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=max_workers))
    heatmap_pb2_grpc.add_HeatmapServiceServicer_to_server(
        HeatmapServicer(), server
    )
    server.add_insecure_port(f"[::]:{port}")
    server.start()
    logger.info(f"Heatmap gRPC server listening on port {port} — Ctrl+C to stop")

    def _shutdown(sig, frame):
        logger.info("Shutting down...")
        server.stop(grace=5)
        sys.exit(0)

    signal.signal(signal.SIGINT,  _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)
    server.wait_for_termination()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Heatmap gRPC Server")
    parser.add_argument("--port",        type=int, default=50052)
    parser.add_argument("--max-workers", type=int, default=10)
    args = parser.parse_args()
    serve(port=args.port, max_workers=args.max_workers)
