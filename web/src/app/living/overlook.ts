import type { Pose } from "./frame.ts";

/** Degrees that the camera of the 3D map looks down from the horizon, and that it is turned from north. */
export const TILT = 20, AZIMUTH = 25;
const MARGIN = 0.86;               // of the way from the middle of the map to its edges
const NEAREST = 600;               // metres

/** The pose from which the map shows all points, as large as they fit. `lens` is how many times as far as half the
 * height of the picture the camera stands from it, `aspect` the width of the map over its height. */
export function overlook(
  points: readonly (readonly [number, number, number])[], lens: number, aspect: number, height: (x: number, z: number) => number,
): Pose {
  const az = (AZIMUTH * Math.PI) / 180, sin = Math.sin((TILT * Math.PI) / 180), cos = Math.cos((TILT * Math.PI) / 180);
  const across = lens / aspect / MARGIN, along = lens / MARGIN;
  let pose: Pose = { x: points[0]?.[0] ?? 0, z: points[0]?.[2] ?? 0, dist: NEAREST, az: AZIMUTH, tilt: TILT };
  // The camera stands above the ground that it looks at, which is only known once it is placed.
  for (let round = 0; round < 4; round++) {
    const ground = height(pose.x, pose.z);
    let left = -Infinity, right = -Infinity, near = -Infinity, far = -Infinity;
    for (const [x, y, z] of points) {
      const u = x * Math.cos(az) + z * Math.sin(az), v = x * Math.sin(az) - z * Math.cos(az), up = y - ground;
      const closer = up * sin - v * cos, rise = along * (v * sin + up * cos);
      // How far the camera has to be for the point to stay inside each edge.
      left = Math.max(left, closer - across * u);
      right = Math.max(right, closer + across * u);
      near = Math.max(near, closer - rise);
      far = Math.max(far, closer + rise);
    }
    if (left === -Infinity) break;
    const u = (right - left) / (2 * across), v = (far - near) / (2 * along * sin);
    const dist = v * cos + Math.max((left + right) / 2, (near + far) / 2);
    pose = { ...pose, x: u * Math.cos(az) + v * Math.sin(az), z: u * Math.sin(az) - v * Math.cos(az), dist: Math.max(NEAREST, dist) };
  }
  return pose;
}
