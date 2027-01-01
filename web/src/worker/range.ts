/** First and last byte of the one range that a request asks for, null when it asks for none that we serve, or
 * "outside" when the file is shorter. */
export function parseRange(header: string | null, size: number): [number, number] | null | "outside" {
  const [, from, to] = /^bytes=(\d*)-(\d*)$/.exec(header?.trim() ?? "") ?? [];
  if (!from && !to) return null;
  const first = from ? Number(from) : Math.max(0, size - Number(to));
  const last = from && to ? Math.min(Number(to), size - 1) : size - 1;
  if (from && to && Number(to) < first) return null;
  return first >= size ? "outside" : [first, last];
}
