// Puts the 3D basemap in public/living, which git ignores: the page "Living Places" of the living-world repository, as
// apps/pge of spatial_intelligence holds it built, and the map tiles of the places of living.json.
//
//   npm run living -- [--page <folder of the built page>] [--world <checkout of living-world>]
//
// Both default to checkouts next to this repository. The walkable street view and its models (most of the page's size)
// are left out: the viewer does not offer it. Tiles that living-world keeps are copied. Others are made with its own
// tool from Overture's archives, which needs the network, and are then kept in public/living from one run to the next.
import { execFileSync } from "node:child_process";
import { cpSync, existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, renameSync, rmSync, statSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { basename, dirname, join, resolve } from "node:path";
import { parseArgs } from "node:util";

const web = resolve(import.meta.dirname, ".."), out = join(web, "public/living");
const git = execFileSync("git", ["rev-parse", "--path-format=absolute", "--git-common-dir"], { cwd: web, encoding: "utf8" }).trim();
const beside = resolve(dirname(git), "..");             // also right in a worktree
const { values } = parseArgs({ options: { page: { type: "string" }, world: { type: "string" } } });
const page = resolve(values.page ?? join(beside, "spatial_intelligence/apps/pge/living"));
const world = resolve(values.world ?? join(beside, "living-world"));
const stop = (text) => { console.error(text); process.exit(1); };
if (!existsSync(join(page, "index.html"))) stop(`No built Living page in ${page}. Give its folder with --page.`);

const json = (file) => JSON.parse(readFileSync(file, "utf8"));
const places = json(join(web, "living.json"));
const tiles = (folder, slug) => existsSync(join(folder, slug, "buildings.pmtiles"));

// The page and every file that it can reach by name.
const all = readdirSync(join(page, "assets")), wanted = new Set();
const reach = (text) => {
  for (const name of all)
    if (!wanted.has(name) && !name.startsWith("street-") && text.includes(name)) {
      wanted.add(name);
      if (/\.(js|css)$/.test(name)) reach(readFileSync(join(page, "assets", name), "utf8"));
    }
};
reach(readFileSync(join(page, "index.html"), "utf8"));
const release = [...wanted].filter((name) => name.endsWith(".js"))
  .map((name) => /\/tiles\/(\d{4}-\d\d-\d\d\.\d+)\//.exec(readFileSync(join(page, "assets", name), "utf8"))?.[1]).find(Boolean);
if (!release) stop("The Living page does not say which release of Overture it reads.");

const next = mkdtempSync(join(web, "public/.living-"));
try {
  for (const name of ["index.html", "icon.svg", "media"]) cpSync(join(page, name), join(next, name), { recursive: true });
  for (const name of wanted) cpSync(join(page, "assets", name), join(next, "assets", name));
  if (existsSync(join(world, "LICENSE"))) cpSync(join(world, "LICENSE"), join(next, "LICENSE.txt"));

  const index = (folder) => (existsSync(join(folder, "index.json")) ? json(join(folder, "index.json")) : null);
  const sources = [join(out, "tiles"), join(world, ".geo/live-tiles"), join(page, "tiles")].filter((folder) => index(folder)?.release === release);
  const kept = [], missing = [];
  for (const place of places) {
    const from = sources.find((folder) => tiles(folder, place.slug) && index(folder).places.some((p) => p.slug === place.slug && p.half >= place.half));
    if (!from) { missing.push(place); continue; }
    cpSync(join(from, place.slug), join(next, "tiles", place.slug), { recursive: true });
    kept.push(index(from).places.find((p) => p.slug === place.slug));
  }
  if (missing.length) kept.push(...make(missing, join(next, "tiles")));
  mkdirSync(join(next, "tiles"), { recursive: true });
  writeFileSync(join(next, "tiles/index.json"), JSON.stringify({ release, places: kept }, null, 1) + "\n");
  rmSync(out, { recursive: true, force: true });
  renameSync(next, out);
  const size = readdirSync(out, { recursive: true }).reduce((sum, name) => sum + statSync(join(out, name)).size, 0);
  console.log(`public/living: ${(size / 1e6).toFixed(0)} MB, tiles of ${kept.map((p) => p.name).join(", ")}`);
} finally {
  rmSync(next, { recursive: true, force: true });
}

/** With tools/live_tiles.ts of living-world, in a temporary folder: nothing is written there. */
function make(list, to) {
  if (!existsSync(join(world, "tools/live_tiles.ts"))) stop(`The tiles of ${list.map((p) => p.name).join(", ")} have to be made, and ${world} is no checkout of living-world. Give it with --world.`);
  const temporary = mkdtempSync(join(tmpdir(), "living-"));
  try {
    mkdirSync(join(temporary, "tools"));
    for (const name of ["tools/live_tiles.ts", "package.json", "tsconfig.json"]) cpSync(join(world, name), join(temporary, name));
    for (const name of ["web", "node_modules"]) symlinkSync(join(world, name), join(temporary, name));
    writeFileSync(join(temporary, "tools/live_places.json"), JSON.stringify(list));
    execFileSync(join(world, "node_modules/.bin/tsx"), ["tools/live_tiles.ts"], { cwd: temporary, stdio: "inherit" });
    const made = json(join(temporary, ".geo/live-tiles/index.json"));
    if (made.release !== release) stop(`living-world reads Overture ${made.release} and the built page ${release}: build the page again.`);
    for (const place of made.places) {
      if (!list.some((p) => p.slug === place.slug)) stop(`living.json has no slug ${basename(place.slug)}`);
      cpSync(join(temporary, ".geo/live-tiles", place.slug), join(to, place.slug), { recursive: true });
    }
    return made.places;
  } finally {
    rmSync(temporary, { recursive: true, force: true });
  }
}
