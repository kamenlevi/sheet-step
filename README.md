# sheet-step

**Give it one traced sheet of a scroll, and it lays the next sheets beside it and marks where it is sure.**

![Cut across the sheets of patch S02](figures/cut_S02.png)

*The best of twelve test patches on PHerc 0139, cut across the sheets. A middling one and the wrong one stand
[below](#a-middling-patch-and-the-wrong-one). Grey: the public surface map. Black: the traced sheet the tool was
given. Orange and violet, dashed: the two sheets it laid. Blue: the sheets traced by the Vesuvius Challenge team,
which it never saw.*

Tracing a rolled papyrus sheet is slow. But neighbouring sheets run side by side, so one good trace says a lot about
the next. sheet-step uses that. It follows the whole neighbour at once, not point by point, on the surface map that
the Vesuvius Challenge has published. No network, no graphics card: about 10 seconds of computing for two new sheets
of 2.2 x 2.2 cm.

In a test on twelve patches chosen beforehand, **11 of 12 second sheets were right**. A plain way we wrote for
comparison, every point to the next layer of the same map, gets 8 of 12. Pushing the start sheet outward by one
distance gets 0 of 12. Read [what it doesn't do](#what-it-doesnt-do) before you trust it on another scroll.

## Run it

Python 3.10 or newer and a C compiler (on a Mac: `xcode-select --install`). It was tried on a Mac with Python 3.14.
Linux should work the same way, but wasn't tried. Windows isn't supported.

```
pip install -r requirements.txt
python examples/made_up_roll.py
```

This makes a small roll by program, lays two sheets in it and holds them against the true ones. It takes about half
a minute, needs no download, and leaves a picture in `examples/output/cut.png`.

On a real scroll, here one patch of PHerc 0139 (loads about 150 MB from the public server):

```
B=https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139
python -m sheet_step lay \
  $B/segments/20260306000001-w051_2026030600/mesh/20260306000001-on-20250728140407-9.362um-t2.tifxyz \
  $B/representations/predictions/surfaces/20250728140407-surface-20260413222639-surface-m7-L0-th0.2.zarr \
  --crop 0 115 115 230 --side outward --out laid --cache cache
```

**In:** a sheet as a tifxyz folder and a surface map as OME-Zarr (version 2), from disk or from a web address. Both
must be in the same voxels, with a node about every 20 voxels. Leave out `--crop` to lay the neighbours of a whole
sheet; it is then done in overlapping tiles. Give it 100 nodes a side or more: on small crops it is rarely sure.

**Out:** for each new sheet a tifxyz folder with the same rows and columns as the start sheet, in it `sure.tif`
(255 = the tool is sure), and one `summary.json`.

| command | what it does |
|---|---|
| `lay SHEET MAP --out F` | one or two sheets outward, inward or both (`--side`, `--steps`) |
| `between SHEET SHEET2 MAP --out F` | the sheet between two known ones, laid from both sides; `safe.tif` marks where both agree |
| `compare SHEET NEW KNOWN` | holds a new sheet against a traced one |

**Machine:** one core, 1.6 GB of memory, no graphics card. A 2.2 x 2.2 cm patch, two steps: about 10 seconds on an Apple
laptop, plus loading (1 to 2 minutes the first time). Larger sheets go tile by tile and need no more memory. The
scripts in `benchmark/` that repeat the whole test need up to 5 GB.

## Results

PHerc 0139 has 37 neighbouring loops traced by the Challenge team, so both next sheets are known there. Twelve
patches of 2.2 x 2.2 cm were chosen by lot before the first try, on loops the program had not been built on. The
program was frozen, laid two sheets outward from each patch, once, and only then were the traced ones opened. The
second sheet starts from the program's own first one.

A point is right if it lies within 6 voxels (56 micrometres) of the traced sheet. A patch is right if 65 of 100
points of its *second* sheet are. The bar was set beforehand: nine of twelve.

| second sheet, share right | S01 | S02 | S03 | S04 | S05 | S06 | S07 | S08 | S09 | S10 | S11 | S12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **sheet-step** | .66 | .97 | .74 | .89 | .65 | .82 | .95 | .71 | .86 | .69 | .84 | **.52** |
| plain way: next layer | .60 | .81 | .68 | .87 | .51 | .67 | .86 | .68 | .79 | .66 | .63 | .45 |
| blind copy | .34 | .21 | .61 | .38 | .49 | .25 | .29 | .45 | .36 | .45 | .44 | .63 |

The *blind copy* is the start sheet pushed outward by one and the same distance everywhere: the true middle distance
of the traced sheet. Nobody could know that distance beforehand, so the comparison favours the copy.

The *plain way* lets every point go along its own normal to the next layer of the map, then smooths over its
neighbours. We wrote it ourselves for this comparison, its rule stood before it was counted, and nothing in it was
tuned. It uses the same map.

| mean over the twelve | first sheet | second sheet | patches right |
|---|---|---|---|
| **sheet-step** | .870 | .776 | **11 of 12** |
| plain way: next layer | .801 | .684 | 8 of 12 |
| blind copy | .601 | .407 | 0 of 12 |

So the public map does much of the work, and laying the whole sheet at once adds a modest step: better on all twelve
patches, with about 3 in 10 fewer wrong points on the second sheet. sheet-step was not compared with the
Challenge's own tracing tools.

![All twelve patches beside the blind copy](figures/error_map.png)

**Where the tool says "sure" it is right more often.** That is 43 of 100 points:

| | right where sure | right elsewhere |
|---|---|---|
| first new sheet | .956 | .804 |
| second new sheet | .929 | .657 |

**A sheet between two known ones** is the safer use. Laid from both sides on 31 patches of the same scroll, half the
ground was "safe" (both sides agree, and both known sheets are well away), and there .967 of the points were right.
The plain middle between the two known sheets was right on .69. This number is kind: 18 of the 31 patches had been
used to tune the program. The 13 others gave .968.

**One step on another scroll.** The published strip crop1711 of PHerc 0211 runs past itself by one turn. One step from
it, across the roll, lands within 4 voxels of its own next turn on .94 of 2.1 cm2, both ways (a second count: .96).
Always guessing the same distance gives .72 at most. Where the gap is unusual it is .88 and .89, against .23 at most.
This is one step at one place, on the strip's better ground, and the strip may have been traced with the same kind of
surface map. Two steps, and other places of this scroll, were not tested.

### A middling patch and the wrong one

![S03](figures/cut_S03.png)
![S12](figures/cut_S12.png)

Always the middle row of the patch, nobody picked it. In both cuts the fault begins where the surface map (grey) has
no layer on the first traced sheet (lower blue line). The tool then takes the next layer it finds, and from there on
it is one sheet too far.

### The same in the scan

![S03 in the scan](figures/scan_cut_S03.png)
![S09 in the scan](figures/scan_cut_S09.png)

Yellow: the start sheet. Only these two of the twelve are shown in the scan itself, because the others touch parts of
this scroll that we hold back for other tests.

### The surface it gives, with its fibres

![A new field](figures/new_field.png)

One more field of 1.1 x 1.1 cm, drawn by lot after the test and laid once, so it is no thirteenth test patch. Left:
the scan on the sheet laid by the tool, one voxel thick, nothing averaged. Middle: the same on the traced sheet.
Right: the distance between the two; white means that the traced sheet has a hole there. .863 of the first new sheet
lies within 6 voxels of the traced one, .856 of the second; a blind copy gets .561 and .400.

## What it doesn't do

- **Two patches are right by a hair** (.656 and .651; the bar is .65). Measured by plain distance in space it is 10 of
  12.
- **Counted from the traced sheet's side** (how much of it is covered by the new one) only **8 of 12** reach .65.
- **Narrow gaps are its weak side.** On S12, the wrong patch, the sheets lie 12 voxels or less apart on most of the
  area. Half of its second sheet lies one sheet too far, and the blind copy does better.
- **Going out and back again is worthless as a check.** The way back met the start sheet on all twelve patches, on the
  wrong one too.
- **It doesn't count sheets.** Whether one sheet or two lie between two known ones was tried twice and is not noticed
  well enough. Call the result "a new sheet", not "the next turn".
- **One scroll, and kind ground.** Two steps were tested on PHerc 0139 alone, and it has clear layers. The surface map
  may have been trained on these very loops. On another scroll expect less, and look at the cut before you use a
  sheet.
- "Sure" is a share of weight inside the program, not a probability. Its threshold was set on PHerc 0139.
- It finds no ink and says nothing about writing.

## How it works

1. The start sheet is laid flat along its own smoothed normals. The surface map around it becomes a box: rows,
   columns, depth.
2. Four ordered sheets are laid in the box at once. Number 0 is held to the start sheet. Number 1 is the answer. The
   ones behind it are there so that number 1 doesn't skip a layer.
3. A set of sheets is cheap if each lies on a layer of the map, no layer is left over, two sheets keep 6 voxels
   apart, and depth changes little from column to column. Where the start sheet is crumpled, more change is allowed.
4. All sets are weighed against each other by message passing (tree-reweighted sum-product, Wainwright, Jaakkola and
   Willsky). Each point gets the depth with most of the weight; the share of weight there is how sure it is.
5. The second step does the same from the new sheet.

The code is short: `sheet_step/step.py` (the method), `solver.c` (the two slow loops), `settings.py` (every setting,
with one line each), `surface_map.py` (reads the zarr).

## Check it yourself

```
python -m unittest discover tests                 # 20 seconds, no download
python benchmark/repeat_test.py out S03 S12       # two of the twelve patches, about 150 MB each
python benchmark/repeat_test.py out               # all twelve, about 1.7 GB
python benchmark/next_layer.py out                # the plain way, on the same patches
python benchmark/figures.py out figures_again     # the pictures
```

The version here is a tidied one. Given the same pieces of the map, it lays the tested sheets again at every node, to
within 0.001 voxel. The tested run had not loaded some pieces at the far end of its boxes; this version loads them
all. That moves a few nodes on four patches by up to 10.7 voxels (most nodes on S09: 341 of some 13,000) and changes
no share in the table by more than .001.

The program was built on 33 other patches of the same scroll, on loops 30 to 47: tuned on 20 of them, looked at once
on the 13 others (12 right). The twelve test patches lie on loops 23 to 27 and 50 to 57.

## Data, licences, credits

- Code: MIT, see `LICENSE`.
- The scan, the surface map and the traced loops of PHerc 0139 are by the **Vesuvius Challenge** and its partners,
  published at `vesuvius-challenge-open-data` under **CC BY-NC 4.0**. This package ships none of them; the scripts
  load them from there. The pictures in `figures/` show parts of them and fall under the same licence.
- Scan: volume 20250728140407 (9.362 micrometres). Surface map: `surface-m7`, 13 April 2026. Loops: segments w023 to
  w059; `benchmark/patches_0139.json` lists every one used.
- The strip crop1711 of PHerc 0211 is by **Priyank Aranke** (CC BY-NC 4.0). It isn't shipped here.
- tifxyz is the format of the Challenge's VC3D.
- This tool was written and tested with the help of AI (Claude).
- More from the same work: [painted-ink](https://github.com/kamenlevi/synthetic-ink/tree/main/mixed-ink),
  [ink-lookalikes](https://github.com/kamenlevi/ink-lookalikes),
  [herculaneum-lab-notes](https://github.com/kamenlevi/herculaneum-lab-notes).
