# MTMC — Different roads, same cars (c001 & c004)

Cameras **c001** and **c004** view **different road segments** (no overlapping area). The same vehicles appear in both as they drive from one stretch to the other. Re-ID assigns the same global track ID across both views.

| File | Description |
|------|--------------|
| **`mtmc_long.mp4`** | 30 s time-aligned side-by-side; all vehicles with global ID. Same ID in left and right = same vehicle across different roads. |

**Regenerate:**  
`python scripts/make_mtmc_video.py --cam-a c001 --cam-b c004 --non-overlapping`

(67 shared vehicle IDs in GT between c001 and c004.)
