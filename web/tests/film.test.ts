import { expect, test } from "vitest";
import { sendPart } from "../src/worker/film.ts";

const film = () => new Response("0123456789", { headers: { "Content-Type": "video/mp4", ETag: '"a"' } });
const send = (headers: Record<string, string>, asset = film()) =>
  sendPart(new Request("https://viewer.test/assets/film.mp4", { headers }), asset);

test.each([
  ["bytes=0-", "0-9", "0123456789"], ["bytes=2-4", "2-4", "234"], ["bytes=7-99", "7-9", "789"],
  ["bytes=-3", "7-9", "789"], ["bytes=-99", "0-9", "0123456789"],
])("%s", async (Range, sent, body) => {
  const answer = await send({ Range });
  expect(answer.status).toBe(206);
  expect(await answer.text()).toBe(body);
  expect(answer.headers.get("Content-Range")).toBe(`bytes ${sent}/10`);
  expect(answer.headers.get("Content-Type")).toBe("video/mp4");
});

test.each<Record<string, string>>([
  {}, { Range: "bytes=4-2" }, { Range: "bytes=-" }, { Range: "bytes=1-2,4-5" }, { Range: "lines=1-2" },
  { Range: "bytes=2-4", "If-Range": '"older"' },
])("sends the whole film for %j", async (headers) => {
  const answer = await send(headers);
  expect(answer.status).toBe(200);
  expect(await answer.text()).toBe("0123456789");
  expect(answer.headers.get("Accept-Ranges")).toBe("bytes");
});

test.each(["bytes=10-", "bytes=-0"])("%s is beyond the end", async (Range) => {
  const answer = await send({ Range });
  expect(answer.status).toBe(416);
  expect(answer.headers.get("Content-Range")).toBe("bytes */10");
});

test("other answers pass through", async () => {
  expect((await send({ Range: "bytes=0-" }, new Response(null, { status: 304 }))).status).toBe(304);
  expect((await send({ Range: "bytes=0-" }, new Response("x", { status: 404 }))).status).toBe(404);
});
