---
title: 3PhUPFFMDemo
emoji: 🖼️
colorFrom: yellow
colorTo: red
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Unbalanced Power Flow Foundation Model demo
models:
  - thtank/3PHUPFFM
---

# 3PHUPFFM feeder viewer

A demo of [3PHUPFFM](https://huggingface.co/thtank/3PHUPFFM), a foundation model for three-phase
unbalanced power flow. Choose one of 1,034 distribution networks or import your own, set load and
solar, and compare what the model predicts with the exact solver.

| Page | What it shows |
| --- | --- |
| Overview | A video of 5½ minutes, with subtitles, on why the model was built and how to use it |
| 1 Network Model List | All networks with their size, to filter, sort, open and import |
| 2 Network Model Viewer | Lines, transformers, loads, PV, regulators and capacitor banks on a map |
| 3 Power Flow | Predicted voltages, the predicted chance of convergence, and the error against the exact solver |
| 4 Controls | Where the model predicts regulators and capacitor banks settle |
| 5 Results | Predicted and calculated values side by side for every bus, line, transformer, regulator, capacitor bank, load and PV unit |

No network is a utility's. There are 11 synthetic SMART-DS feeders, placed on real streets, 1,020 generated
ones for voltage systems around the world, and the IEEE 13-, 123- and 9,500-node test feeders. The last two
groups have no location.

## Import a network

| File | From |
| --- | --- |
| `.dss` | OpenDSS script; choose all files of the model, or a `.zip` of its folder |
| `.m`, `.mat` | MATPOWER case |
| `.raw` | PSS/E power flow case |
| `.dgs` | PowerFactory DGS export |
| `.xml`, `.rdf` | CIM feeder (CIM100), or all files of a CGMES model together |

Your files are sent to this Space and read there. Scripts are read, not run, and pickle files are
refused. The files are deleted once they are read. The network stays in the server's memory until other imports replace it or the Space restarts, and only your browser
knows its name. Up to 50 MB and 20,000 terminals (one per phase or neutral of a bus) are accepted. What the reader
had to assume is listed under "Import notes".

## How it works

This is a Docker Space. One Python process (`web/service/space.py`) serves the page and runs the model with
PyTorch, one calculation at a time. The four scenarios in the menu were computed in advance; sliders and
imported networks use the live model. `site.tar` holds the built page and the results computed in advance,
`networks.tar.gz` the networks. The server's code is in `web/` of this repository; the model comes from
[fgonzales11/3PHUPFFM](https://github.com/fgonzales11/3PHUPFFM).

The model predicts voltages; currents and powers are worked out from them. The street map comes from
[OpenFreeMap](https://openfreemap.org), so your browser sends requests to `tiles.openfreemap.org`.

Pages 2 to 4 open on a 3D map; the layers button switches to 2D. In 3D any network is drawn along the streets
of Noe Valley, San Francisco, for illustration, whatever its real place. The city is the page of
[Living World](https://github.com/fgonzales11/living-world) (MIT), with data of OpenStreetMap and Overture Maps.
This Space serves it; for imagery, terrain and
weather your browser may also send requests to `basemap.nationalmap.gov`, `imagery.nationalmap.gov`,
`tiles.mapterhorn.com` and `api.open-meteo.com`.

An earlier demo that runs entirely in the browser is at
[thtank/3PhUPFFMDemo](https://huggingface.co/spaces/thtank/3PhUPFFMDemo).
