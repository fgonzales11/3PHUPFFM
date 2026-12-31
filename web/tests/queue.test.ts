import { expect, test } from "vitest";
import { createQueue } from "../src/worker/queue.ts";

/** Work that ends when the test says so. */
function job() {
  let finish!: (value: string) => void;
  let fail!: (error: Error) => void;
  const done = new Promise<string>((resolve, reject) => ([finish, fail] = [resolve, reject]));
  const started = { value: false };
  return { started, finish, fail, work: () => ((started.value = true), done) };
}

const stay = () => new AbortController().signal;
const pause = () => new Promise((resolve) => setTimeout(resolve));

test("work runs one at a time, the latest request first", async () => {
  const run = createQueue(4);
  const [a, b, c] = [job(), job(), job()];
  const results = [a, b, c].map(({ work }) => run(stay(), work));
  await pause();
  expect([a, b, c].map(({ started }) => started.value)).toEqual([true, false, false]);
  a.finish("a");
  await pause();
  expect([a, b, c].map(({ started }) => started.value)).toEqual([true, false, true]);
  c.finish("c");
  b.finish("b");
  expect(await Promise.all(results)).toEqual(["a", "b", "c"]);
});

test("when too many wait, the oldest is turned away and never the latest", async () => {
  const run = createQueue(2);
  const [a, old] = [job(), job()];
  const first = run(stay(), a.work);
  const oldest = run(stay(), old.work);
  const others = ["b", "c"].map((name) => run(stay(), async () => name));
  await expect(oldest).rejects.toThrow("busy");
  a.finish("a");
  expect(await Promise.all([first, ...others])).toEqual(["a", "b", "c"]);
  expect(old.started.value).toBe(false);
});

test("visitors who have left are skipped and take no place", async () => {
  const run = createQueue(2);
  const [a, b] = [job(), job()];
  const gone = new AbortController();
  const first = run(stay(), a.work);
  const stays = run(stay(), async () => "stays");
  const left = run(gone.signal, b.work);
  gone.abort();
  const last = run(stay(), async () => "last");
  await expect(left).rejects.toThrow();
  a.finish("a");
  expect(await Promise.all([first, stays, last])).toEqual(["a", "stays", "last"]);
  expect(b.started.value).toBe(false);
});

test("a failure does not stop the queue", async () => {
  const run = createQueue(2);
  const a = job();
  const failed = run(stay(), a.work);
  const next = run(stay(), async () => "next");
  a.fail(new Error("no"));
  await expect(failed).rejects.toThrow("no");
  expect(await next).toBe("next");
});
