/** Sends the part of a film that a player asks for. Static assets on Cloudflare are only ever sent
    whole, and Safari then plays nothing. */
export async function sendPart(request: Request, asset: Response): Promise<Response> {
  if (asset.status !== 200) return asset;
  const film = await asset.arrayBuffer();          // the asset does not state its length
  const size = film.byteLength;
  const headers = new Headers(asset.headers);
  headers.set("Accept-Ranges", "bytes");
  const older = request.headers.get("If-Range");
  const part = older === null || older === headers.get("ETag") ? parse(request.headers.get("Range") ?? "", size) : null;
  if (!part) return new Response(film, { headers });
  const [first, last] = part;
  if (first > last) return new Response(null, { status: 416, headers: { "Content-Range": `bytes */${size}` } });
  headers.set("Content-Range", `bytes ${first}-${last}/${size}`);
  return new Response(new Uint8Array(film, first, last - first + 1), { status: 206, headers });
}

/** The first and the last byte, or null for the whole file. The first comes after the last if the file has none of them. */
function parse(range: string, size: number): [number, number] | null {
  const [, first = "", last = ""] = /^bytes=(\d{0,15})-(\d{0,15})$/.exec(range) ?? [];
  if (!first) return last ? [Math.max(size - Number(last), 0), size - 1] : null;
  if (last && Number(last) < Number(first)) return null;
  return [Number(first), Math.min(Number(last || size), size - 1)];
}
