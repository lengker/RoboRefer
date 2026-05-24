# Qualitative Analysis

Source: `/home/dora/lyh/task1.2/runs/refspatial/RoboRefer-2B-SFT-Depth/cases.jsonl`
Total samples: 277 | Success: 134 | Failures: 143

## Error Taxonomy (heuristic)

| Category | Count | Share |
|---|---:|---:|
| success | 134 | 48.4% |
| spatial_misread | 43 | 15.5% |
| referring_ambiguity | 23 | 8.3% |
| reasoning_chain_break | 70 | 25.3% |
| format_failure | 0 | 0.0% |
| out_of_mask_localization | 7 | 2.5% |

## By Task

### Location
- success: 50
- spatial_misread: 20
- reasoning_chain_break: 18
- out_of_mask_localization: 6
- referring_ambiguity: 6
### Placement
- success: 51
- reasoning_chain_break: 25
- spatial_misread: 13
- referring_ambiguity: 11
### Unseen
- success: 33
- reasoning_chain_break: 27
- spatial_misread: 10
- referring_ambiguity: 6
- out_of_mask_localization: 1

## Example Failures

### out_of_mask_localization
- Q0 (Location, step=1): acc=0.0, pred=`[(0.999, 0.000)]`
  - prompt: Please point out the orange box.
- Q10 (Location, step=3): acc=0.0, pred=`[(0.018, 0.209)]`
  - prompt: Please point to the white bottle on the table that is closest to the green bottle on the left.
- Q27 (Location, step=3): acc=0.0, pred=`[(0.971, 0.752)]`
  - prompt: Please point out the gray box on the far right of the first shelf of the white bookshelf.

### referring_ambiguity
- Q4 (Location, step=2): acc=0.0, pred=`[(0.685, 0.481)]`
  - prompt: Please point out the brown box on the shelf.
- Q5 (Location, step=1): acc=0.0, pred=`[(0.932, 0.733)]`
  - prompt: Please point out the gray clothes.
- Q6 (Location, step=2): acc=0.0, pred=`[(0.770, 0.363)]`
  - prompt: Please point out the brown vase on the bookshelf.

### spatial_misread
- Q9 (Location, step=2): acc=0.0, pred=`[(0.675, 0.402)]`
  - prompt: Please point to the left pillow on the sofa.
- Q17 (Location, step=2): acc=0.0, pred=`[(0.633, 0.511)]`
  - prompt: Please point out the object on the right of the shovels.
- Q25 (Location, step=1): acc=0.0, pred=`[(0.456, 0.481)]`
  - prompt: Please point to the blue glove that is farthest from the viewer.

### reasoning_chain_break
- Q19 (Location, step=3): acc=0.0, pred=`[(0.471, 0.320)]`
  - prompt: Please point out the blue object on the second level of the wooden shelf.
- Q21 (Location, step=3): acc=0.0, pred=`[(0.396, 0.317)]`
  - prompt: Please point to the gray object behind the wall where the fire extinguisher is located.
- Q22 (Location, step=3): acc=0.0, pred=`[(0.393, 0.317)]`
  - prompt: Please point out the blue object on the same platform as the microwave oven.
