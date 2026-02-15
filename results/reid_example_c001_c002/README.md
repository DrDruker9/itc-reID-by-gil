# Cross-camera re-identification example (CityFlowV2 training S01)

**Same vehicle (GT ID 7)** seen in two cameras:

- **Left:** Camera c001  
- **Right:** Camera c002  

The same **track ID (Global ID 7)** is shown on the vehicle in both views — re-identification across cameras.

### Files

| File | Description |
|------|--------------|
| **`mtmc_long.mp4`** | **Long MTMC video (30 s)**: time-aligned side-by-side c001 and c002. All vehicles have their **global track ID** drawn; same ID in both views = same vehicle (re-ID). Multiple targets visible (MTMC). |
| **`reid_same_track_id.mp4`** | Short clip (~1 s): same vehicle (ID 7) highlighted in both cameras. |
| `reid_example_same_vehicle.jpg` | Static image: one crop from each camera for the same vehicle. |

Evaluation on this pair gives 94.23% CMC@1 with the CityFlow checkpoint.

**Regenerate:**  
- Long MTMC video: `python scripts/make_mtmc_video.py`  
- Short re-ID clip: `python scripts/make_reid_video.py`
