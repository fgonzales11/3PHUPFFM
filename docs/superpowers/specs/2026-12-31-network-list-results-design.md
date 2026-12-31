# Network list and results pages

**Status:** approved in conversation on 2026-12-31. Extends
[the feeder viewer](2026-12-30-web-feeder-viewer-design.md).

## Why

Find any network quickly, then check the model against the exact calculation
element by element.

## Pages

1. **Network Model List** (new, opens first)
2. **Network Model Viewer** (was Network Model)
3. **Power Flow** (was 2)
4. **Controls** (was 3)
5. **Results** (new)

## Networks

Each network is listed once: 1,031 in total.

| Category | Networks | Sub-set | Name |
|---|---|---|---|
| Example | the 10 synthetic ones already in the viewer | 50 Hz or 60 Hz systems | as before |
| SMART-DS | the 11 bundled ones | substation, for example `p3rhs0_1247` | as before |
| Generated | the other 1,010 of `networks/synthetic_v05` | region and voltage, for example `Europe, 20 kV` | file name |

## Network Model List

- Columns: View button, Category, Sub-set, Name, Buses, Lines, Transformers,
  Loads, PV, Total load. A click on a heading sorts.
- Filters: text search, category, sub-set (of the chosen category), smallest and
  largest number of buses, with or without PV. They stay set while the reader
  visits other pages. A line says how many networks match.
- **View** opens the network in the Network Model Viewer.

## Dataset box

On every page. The reader types to search, options are grouped by category. On
the list page a choice opens the viewer; elsewhere it stays on the page.

## Results

- Tabs: Buses, Lines, Transformers, Regulators, Capacitor banks, Loads, PV.
- One row per element and phase, with predicted, calculated and difference:
  voltage (pu) for buses, loads and PV; current (A) and power (kW) for lines and
  transformers; tap or switch position for regulators and banks.
- Sorting and text search as in the list.
- Values follow the Load and Solar sliders. A switch chooses the controls as
  saved or after they have acted.
- "Predicted" currents and powers are worked out from the predicted voltages;
  the page says so. "Calculated" is the exact solver.
- Without convergence there are no values, and the page says why. Where the
  exact loop replaced the model, the predicted columns are empty.
- No loading in percent for lines: SMART-DS ratings are not credible. Closed
  switches are left out: they have no impedance, so their current does not
  follow from voltages.

## Approaches

- **Results in the scenario answer (chosen).** One request and one file per
  scenario, so sliders and the four scenarios work on every page alike. Costs
  larger files.
- Separate results request. Smaller files for the map pages, but a second model
  run for every slider move on Results.
- Admittances sent to the page, currents calculated there. A second
  implementation of the network equations, in TypeScript.

## Constraints

- `model/threephupffm` does not change.
- The four scenarios work without the live model, for all networks.
- Output of the model is always called predicted; no claim that it is faster.
