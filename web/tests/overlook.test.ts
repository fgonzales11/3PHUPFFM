import { expect, test } from "vitest";
import { overlook, TILT } from "../src/app/living/overlook.ts";

type Point = [number, number, number];
const LENS = 1 / Math.tan((10 * Math.PI) / 180);       // the page's camera sees 20 degrees from top to bottom
const flat = () => 0;

/** Where the page's camera shows a point: -1 to 1 across and up the map. It stands as its `place()` puts it. */
function shown([x, y, z]: Point, pose: ReturnType<typeof overlook>, aspect: number, height: (x: number, z: number) => number) {
  const tilt = (pose.tilt * Math.PI) / 180, az = (pose.az * Math.PI) / 180;
  const east = x - pose.x, up = y - height(pose.x, pose.z), south = z - pose.z;
  const right = east * Math.cos(az) + south * Math.sin(az), ahead = east * Math.sin(az) - south * Math.cos(az);
  const depth = pose.dist + ahead * Math.cos(tilt) - up * Math.sin(tilt);
  return { x: (right * LENS) / aspect / depth, y: ((ahead * Math.sin(tilt) + up * Math.cos(tilt)) * LENS) / depth };
}

const box = (x0: number, x1: number, z0: number, z1: number, y = 0): Point[] =>
  [[x0, y, z0], [x1, y, z0], [x0, y, z1], [x1, y, z1]];

test("the camera looks across the city, 20 degrees down from the horizon", () => {
  expect(TILT).toBe(20);
  expect(overlook(box(0, 900, 0, 900), LENS, 2, flat).tilt).toBe(20);
});

test.each([
  ["a square network", box(-500, 500, -500, 500), 2],
  ["a network to one side of the centre", box(-3000, -1800, 4000, 6500), 2],
  ["a long network", box(-2000, 2000, -150, 150), 2],
  ["a deep network", box(-150, 150, -2000, 2000), 2],
  ["a narrow map", box(-800, 800, -800, 800), 0.6],
])("%s is all on the map, and fills it", (_, points, aspect) => {
  const pose = overlook(points, LENS, aspect, flat);
  const seen = points.map((point) => shown(point, pose, aspect, flat));
  const reach = Math.max(...seen.flatMap(({ x, y }) => [Math.abs(x), Math.abs(y)]));
  expect(reach).toBeLessThan(0.9);
  expect(reach).toBeGreaterThan(0.75);
});

test("a network on a hillside is all on the map", () => {
  const hill = (x: number, z: number) => 60 + x * 0.1 - z * 0.08;
  const points = box(-700, 700, -700, 700).map(([x, , z]): Point => [x, hill(x, z) + 10, z]);
  const pose = overlook(points, LENS, 2, hill);
  for (const point of points) {
    const { x, y } = shown(point, pose, 2, hill);
    expect(Math.max(Math.abs(x), Math.abs(y))).toBeLessThan(0.9);
  }
});

test("a very small network is not shown from too near", () => {
  const pose = overlook([[10, 0, 20]], LENS, 2, flat);
  expect(pose.dist).toBe(600);
  expect(pose.x).toBeCloseTo(10);
  expect(pose.z).toBeCloseTo(20);
});
