import { describe, expect, test } from "vitest";
import { parseRange } from "../src/worker/range.ts";
import { handleTiles } from "../src/worker/tiles.ts";

test("parseRange", () => {
  expect(parseRange("bytes=0-3", 10)).toEqual([0, 3]);
  expect(parseRange("bytes=4-", 10)).toEqual([4, 9]);
  expect(parseRange("bytes=-3", 10)).toEqual([7, 9]);
  expect(parseRange("bytes=8-99", 10)).toEqual([8, 9]);
  expect(parseRange("bytes=10-12", 10)).toBe("outside");
  expect(parseRange("bytes=-0", 10)).toBe("outside");
  for (const none of [null, "", "bytes=-", "bytes=5-2", "bytes=0-1,4-5", "lines=0-1"]) expect(parseRange(none, 10)).toBeNull();
});

describe("handleTiles", () => {
  /** The ten digits in pieces of three, and how many of the pieces were read. */
  function asset(headers: Record<string, string> = { "Content-Length": "10", ETag: "x" }, status = 200) {
    let read = 0;
    const body = new ReadableStream<Uint8Array>({
      pull(controller) {
        const piece = "0123456789".slice(read * 3, ++read * 3);
        if (piece) controller.enqueue(new TextEncoder().encode(piece));
        else controller.close();
      },
    }, { highWaterMark: 0 });
    return { fetch: () => Promise.resolve(new Response(body, { status, headers })), pieces: () => read };
  }
  const ask = (file: ReturnType<typeof asset>, range?: string) =>
    handleTiles(new Request("https://x/living/tiles/a.pmtiles", { headers: range ? { Range: range } : {} }), file.fetch);

  test.each([["bytes=0-1", "01", "0-1"], ["bytes=2-6", "23456", "2-6"], ["bytes=3-5", "345", "3-5"], ["bytes=-2", "89", "8-9"], ["bytes=7-50", "789", "7-9"]])(
    "%s", async (range, text, place) => {
      const answer = await ask(asset(), range);
      expect([answer.status, answer.headers.get("Content-Range"), answer.headers.get("Content-Length"), answer.headers.get("ETag")])
        .toEqual([206, `bytes ${place}/10`, String(text.length), "x"]);
      expect(await answer.text()).toBe(text);
    });
  test("reads no further than asked", async () => {
    const file = asset();
    await (await ask(file, "bytes=0-1")).text();
    expect(file.pieces()).toBe(1);
  });
  test("outside the file", async () => {
    const answer = await ask(asset(), "bytes=10-");
    expect([answer.status, answer.headers.get("Content-Range")]).toEqual([416, "bytes */10"]);
  });
  test("whole without a range, and what the assets answer otherwise", async () => {
    expect(await (await ask(asset())).text()).toBe("0123456789");
    expect((await ask(asset(undefined, 404), "bytes=0-1")).status).toBe(404);
    expect((await ask(asset({ "Content-Length": "10", "Content-Range": "bytes 0-1/10" }, 206), "bytes=0-1")).headers.get("Content-Range")).toBe("bytes 0-1/10");
  });
});
