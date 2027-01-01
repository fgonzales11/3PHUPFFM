# Feeder viewer

A web page that lists 1,034 distribution networks, shows each on a map and runs
3PHUPFFM on it for any load and solar setting. It runs on Cloudflare: a Worker
serves the page, and one container runs the Python package from this repository.

| Page | What it shows |
|---|---|
| Overview | A video of 5½ minutes, with subtitles, on why the model was built and how to use it |
| 1 Network Model List | All networks with their size, to filter, sort and open |
| 2 Network Model Viewer | Lines, transformers, loads, PV, regulators, capacitor banks, and load by phase |
| 3 Power Flow | Predicted voltages, the predicted chance of convergence, and the error against the exact solver |
| 4 Controls | Where the model predicts regulators and capacitor banks settle, whether the exact control loop agrees, and the voltage error against it |
| 5 Results | Predicted and calculated values side by side for every bus, line, transformer, regulator, capacitor bank, load and PV unit |

The networks come in three categories:

- **Example**: ten generated networks, one for each of ten voltage systems, and
  the IEEE 13-, 123- and 9,500-node test feeders (`networks/ieee/`).
- **SMART-DS**: eleven feeders from a synthetic dataset placed on real streets.
  They are not a utility's network.
- **Generated**: the other 1,010 networks of `networks/synthetic_v06/`. Like the
  examples they have no location, so the streets behind them are invented.

The model predicts voltages. The predicted currents and powers on the Results
page are worked out from those voltages, so a small voltage error can become a
larger current error on a short line. Fuses and other lines with almost no
impedance show the calculated value only: there an error of 0.00001 pu would
change the current by more than 100 A. Closed switches are not listed. Where the page fell
back to the exact control loop, nothing was predicted and those columns are
empty.

The four scenarios in the menu are files computed in advance, so they work while
the container is asleep. Moving a slider asks the live model. Load goes from 0
to 10 times the saved value, solar from 0 to 2 times. The mark on the load
slider is roughly where the exact solver stops converging with solar at 1.
Where the solver does not converge, the page shows no voltages.

## Import a network

The list page takes OpenDSS (`.dss`), MATPOWER (`.m`, `.mat`), PSS/E (`.raw`),
PowerFactory (`.dgs`) and CIM (`.xml`, `.rdf`) files, or a `.zip` of a folder,
up to 50 MB and 20,000 terminals. The files of a CGMES model are read together.
The page sends them to `POST /api/import`. The service reads
them in a process of its own with a time limit, deletes them, and keeps the
last eight networks in memory under names that only their visitors know. The
page keeps the files and sends them again if the service has forgotten the
network. OpenDSS scripts are read by `service/dss_reader.py`, not run, and
see only the uploaded files. Pickle files are refused, also under another
name or in a `.zip`, because opening one can run code.

## The video

The page opens on it. `src/app/overview/` holds a compact copy for the web, its subtitles and the
picture shown before it plays. They are made from the film in [`video/`](../video/README.md); its README has the
commands. Keep `film.mp4` below 25 MiB, the most that Cloudflare takes for one file.

## The 3D basemap

Pages 2 to 4 open on the Living Places city of San Francisco in 3D, with its own
daylight, night and weather. The camera looks across the city, 20 degrees down
from the horizon, from where it sees the whole network, and **Reset view** brings
it back there. The layers button at the bottom left offers 2D instead. The city is
loaded once, when one of these pages is first opened, and they share it.

In 3D every network is drawn around Noe Valley, for illustration: poles at the
kerb with overhead lines along the streets, and loads on the sides of the
buildings. The wires are silver. On pages 3 and 4 the buses, and the secondary
runs and drops from them to the loads, glow in the colours of the voltage scale:
yellow is low, green good and red high, as on the 2D map.
Distances are not to scale; the real places of SMART-DS feeders are
on the 2D map. `src/app/living/` reads the streets and buildings from the city's
own tiles and lays the network out on them.

`npm run living` puts the city in `web/public/living/` (32 MB, which git
ignores). It needs the built page, by default from
`../spatial_intelligence/apps/pge/living`, and for other places than those of
`living.json` that have tiles already, a checkout of `../living-world`. Without
it the page works with the 2D map only. Visitors' browsers ask `api.open-meteo.com`
for the weather, `basemap.nationalmap.gov` and `imagery.nationalmap.gov` for
pictures from above, and `tiles.mapterhorn.com` for heights outside the city.

## Run it locally

You need Docker (running), Node.js 22.19 or later, and Python 3.11 to 3.13. No
Cloudflare account is needed. From the repository root:

```sh
python3.12 -m venv model/.venv
model/.venv/bin/python -m pip install '.[test]'
cd web
npm install
npm run data
npm run living     # optional: the 3D basemap
npm run dev
```

`npm run data` writes about 5,200 files (210 MB) to `web/public/feeders/`, which
git ignores. It uses eight processes and takes a minute or two. Run it again after a change to the feeders, the scenarios or the model.
`npm run dev` builds the container image, which downloads PyTorch the first
time, and then prints the local address.

The map background comes from [OpenFreeMap](https://openfreemap.org), so
visitors' browsers send requests to `tiles.openfreemap.org`. If it cannot be
reached, the feeder is drawn on a plain background. Generated networks have no
real location: the page draws invented streets, blocks and buildings behind them
(`src/app/surroundings.ts`) and says so. Imported networks without coordinates
are drawn on the plain background.

## Tests

```sh
npm test            # page and Worker
npm run typecheck
cd .. && PYTHONPATH=model:web model/.venv/bin/python -m pytest web/service/tests
```

## Add a network

Only use pickle files you trust: opening one can run code.

1. Put the pickle in `networks/examples/`. It needs a `bus_geo` table with a
   position for every bus: columns `Longitude` and `Latitude` for a real
   location, or `x` and `y` in kilometres. A real location can also have a
   `line_geo` table whose `coords` column gives lines their route.
2. Add a line to `feeders.json` with its category and sub-set. Set `geographic` to `true` for longitude and
   latitude, or to `false` for kilometres. The page describes `geographic`
   feeders as SMART-DS data; change that text in `src/app/format.ts` if yours
   is not.
3. If the pickle is in another folder, add its path to `.dockerignore` in the
   repository root. Nothing reaches the container image unless it is listed
   there.
4. Update the number of networks in `service/tests/test_registry.py`, then run
   `npm run data` and the tests.

`generated.json` lists the sets of generated networks. Each set stands for the
ten files `<name>_000.pkl` to `<name>_009.pkl` in `networks/synthetic_v06/`,
without those that `feeders.json` already lists.

The scenarios are in `presets.json`.

## Deploy to Cloudflare

Deployment needs a Cloudflare account on the Workers Paid plan, because
containers are not part of the free plan. Docker has to be running, and
`npm run data` must have been run: the feeder files are uploaded with the page.

```sh
npx cf auth login
npx cf deploy
```

The page is then public. It has no login.

### Cost

The plan costs $5 a month. The container is billed on top while it is awake:
about $0.06 an hour when idle and up to $0.13 an hour when busy, after the
usage included in the plan, which covers about four hours a month. These limits
are set in `cloudflare.config.ts` and `src/worker/index.ts`:

- There is at most one container (`standard-2`: 1 vCPU, 6 GiB of memory).
- It goes to sleep after 5 minutes without a request.
- Each visitor address can make 60 requests a minute.
- At most four requests wait for the model. When more come, the oldest is
  turned away.
- Results are cached for a day, so a repeated scenario does not run the model.
  The local server does not cache, so check this after the first deployment:
  the same slider setting should answer much faster the second time.

A container that never sleeps would cost about $41 a month if idle and about
$92 at full load. Requests, logs and network traffic are billed separately
beyond what the plan includes. These figures use the
[container prices](https://developers.cloudflare.com/containers/platform/pricing/)
of December 2026.

## Deploy to a Hugging Face Space

`service/space.py` serves the page and the model in one process, without
Cloudflare. After `npm run data`, build the files of a Docker Space (about 116 MB
with the 3D basemap)
and try them:

```sh
npm run space
docker build -t 3phupffm-space .space/repo
docker run --rm -p 7860:7860 3phupffm-space
```

Then upload the folder. This replaces what the Space holds:

```sh
hf upload <owner>/<space> .space/repo --type space --delete "*"
```

The free hardware (2 vCPU, 16 GB) is enough. There is no limit per visitor. At
most four requests for a scenario wait, as above, and imports are read one at
a time.
