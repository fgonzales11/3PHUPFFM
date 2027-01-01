import { parseRange } from "./range.ts";

/** The map tiles of the 3D basemap: large files of which it reads small parts. Where static assets are only sent
 * whole, the part is cut from the stream, so that a file is never held in memory. */
export async function handleTiles(request: Request, asset: (request: Request) => Promise<Response>): Promise<Response> {
  const wanted = request.headers.get("Range");
  const file = await asset(request);
  const size = Number(file.headers.get("Content-Length"));
  if (request.method !== "GET" || !wanted || file.status !== 200 || !file.body || !size || file.headers.has("Content-Encoding")) return file;
  const range = parseRange(wanted, size);
  if (!range) return file;
  const headers = new Headers(file.headers);
  headers.set("Accept-Ranges", "bytes");
  if (range === "outside") {
    await file.body.cancel();
    headers.delete("Content-Length");
    headers.set("Content-Range", `bytes */${size}`);
    return new Response(null, { status: 416, headers });
  }
  const [first, last] = range;
  headers.set("Content-Length", String(last - first + 1));
  headers.set("Content-Range", `bytes ${first}-${last}/${size}`);
  return new Response(cut(file.body, first, last + 1), { status: 206, headers });
}

/** The bytes of a stream from one place up to another. The rest is not read. */
function cut(stream: ReadableStream<Uint8Array>, from: number, to: number): ReadableStream<Uint8Array> {
  const reader = stream.getReader();
  let at = 0;
  return new ReadableStream({
    async pull(controller) {
      for (;;) {
        const { done, value } = await reader.read();
        if (done) return controller.close();
        const start = at;
        at += value.byteLength;
        if (at <= from) continue;
        controller.enqueue(value.subarray(Math.max(0, from - start), Math.min(value.byteLength, to - start)));
        if (at >= to) {
          controller.close();
          await reader.cancel();
        }
        return;
      }
    },
    cancel: (reason) => reader.cancel(reason),
  });
}
