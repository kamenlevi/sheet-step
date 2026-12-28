"""All settings, with the values used in every test the README reports.

Lengths are in voxels of the map (9.362 micrometres in the tests), smoothing widths in nodes of the sheet
(one node every 20 voxels). Costs are in units of one whole sheet of the map in one column."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    # the box around the start sheet
    sheets: int = 4                  # sheets laid at once; number 0 is the start sheet, number 1 the answer
    first_depth: int = -18           # where the box begins, seen from the start sheet
    depth: int = 160                 # how deep the box is; too shallow a box was the worst fault in building
    finer: int = 2                   # columns per node spacing in each direction
    normal_smoothing: float = 3.0    # smoothing of the start sheet before its normals are taken
    frame_smoothing: float = 3.0     # smoothing used to calm the start sheet's own bumps ...
    frame_share: float = 0.6         # ... and the share of those bumps that is taken out

    # what a set of sheets pays
    gain: float = 1.0                # won by a sheet that lies on a layer of the map
    skip_cost: float = 0.3           # paid for a layer of the map that no sheet lies on
    bend_cost: float = 0.1           # paid for each voxel of depth change between neighbouring columns
    free_bend: int = 1               # voxels of depth change that cost nothing
    min_gap: int = 6                 # smallest distance between two sheets
    overlap_cost: float = 6.0        # paid for two sheets closer than that
    anchor: float = 0.05             # how firmly sheet 0 is held to the start sheet (per voxel squared)

    # crumpled ground: there the next sheets may bend more, and skipping a layer costs less
    crumple_size: float = 3.2        # bumps of this size (voxels) leave the costs as they are
    crumple_bend: float = 1.0        # how strongly bend_cost follows the bumps
    crumple_skip: float = 1.0        # how strongly skip_cost follows the bumps
    crumple_smoothing: float = 4.0   # width over which the bumps are averaged

    # the search
    temperature: float = 0.2         # how much dearer sets of sheets still count
    tree_weight: float = 0.36        # weight of an edge in tree-reweighted message passing
    sweeps: int = 6                  # sweeps to and fro
    depth_class: int = 2             # voxels a depth class holds
    window: int = 5                  # the answer is the depth with most weight within this distance
    result_smoothing: float = 1.0    # smoothing of the depths found, in columns

    # where the answer is called sure: the share of the weight inside the window, smoothed
    sure_smoothing: float = 3.0
    sure_first: float = 0.988        # threshold for the first new sheet
    sure_second: float = 0.985       # threshold for the second new sheet

    # large sheets are laid in overlapping tiles
    tile: int = 150                  # nodes a side
    tile_overlap: int = 50           # nodes shared with the next tile
