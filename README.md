# gRPC Heatmap Service

Receives per-frame fighter bounding-box data from the ML-Orchestration gateway and returns computed analytics (heatmaps, zone control, pressure/retreat, movement stats).

## Setup

```bash
cd grpc_heatmap
pip install -r requirements.txt
python generate_proto.py        # compile proto once — generates heatmap_pb2.py / heatmap_pb2_grpc.py
```

## Run

```bash
# Terminal 1 — start the server
python server.py                        # default port 50052
python server.py --port 50052           # explicit port

# Terminal 2 — smoke test (sends 30 dummy frames, then fetches analytics)
python client.py
python client.py --benchmark 100        # send 100 frames
python client.py --host 192.168.1.10    # remote server
```

## Project Structure

```
grpc_heatmap/
├── heatmap.proto            ← service contract
├── generate_proto.py        ← compile proto (run once)
├── server.py                ← gRPC server
├── client.py                ← gRPC client + HeatmapClient class
├── requirements.txt
├── README.md
└── (auto-generated after generate_proto.py)
    ├── heatmap_pb2.py
    └── heatmap_pb2_grpc.py
```

## RPCs

| RPC | Description |
|---|---|
| `ProcessFrame` | Send one frame's bbox + img_pos for both fighters. Server computes ring_pos using the provided homography matrix and accumulates it in memory. |
| `GetAnalytics` | Returns heatmap grids (25×25), zone control (3×3), pressure/retreat %, movement stats, and raw ring positions for both fighters. |
| `ResetRound` | Clears all in-memory data for a specific fight/round. |

## Integrating with ML-Orchestration

```python
from client import HeatmapClient

# Build metadata once per round
metadata = HeatmapClient.build_metadata(
    fight="fight_1",
    round=1,
    fps=30.0,
    total_frames=5548,
    ring_corners_img=[[23, 172], [883, 66], [1661, 166], [893, 844]],
    homography_matrix=H.flatten().tolist(),   # NumPy 3x3 → 9 floats
)

with HeatmapClient(host="heatmap-service", port=50052) as client:

    # Send each frame as SAM 2 produces it
    for frame_idx in range(total_frames):
        red_frame  = HeatmapClient.build_fighter_frame(1, frame_idx, red_bbox)
        blue_frame = HeatmapClient.build_fighter_frame(2, frame_idx, blue_bbox)
        client.process_frame(metadata, red_frame, blue_frame)

    # Fetch analytics at end of round (or at any point)
    result = client.get_analytics("fight_1", 1)
    print(result.red_stats.dominant_zone)
    print(result.red_stats.pressure_pct)
```

## Ports

| Service | Port |
|---|---|
| gRPC Keypoints (SAM3D) | 50051 |
| gRPC Heatmap | **50052** |
