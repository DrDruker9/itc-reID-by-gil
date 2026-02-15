# MTMC video — Non-overlapping views (c004 & c005)

Cameras **c004** and **c005** have **non-overlapping** fields of view: they see different stretches of the road. The same vehicle appears in one camera, then later in the other (after driving between views). Re-ID links the same global track ID across both.

| File | Description |
|------|--------------|
| **`mtmc_long.mp4`** | 30 s time-aligned side-by-side; all vehicles with global ID. Same ID in left and right = same vehicle across non-overlapping areas. |

Regenerate: `python scripts/make_mtmc_video.py --cam-a c004 --cam-b c005 --non-overlapping`
