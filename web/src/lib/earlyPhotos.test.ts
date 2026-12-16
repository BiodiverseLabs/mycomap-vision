import assert from "node:assert/strict";
import { test } from "node:test";
import { copySize, EarlyPhotos, lighterCopy, LONG_SIDE } from "./earlyPhotos";

const photo = (name: string) => new File(["x"], name, { type: "image/jpeg" });
const settle = () => new Promise((r) => setTimeout(r, 0));

/** Sends that finish when told to. */
function bench(fail: (name: string) => boolean = () => false) {
  const sent: string[] = [], dropped: string[] = [], waiting = new Map<string, () => void>();
  const early = new EarlyPhotos({
    copy: async (f) => new File(["small"], `copy-${f.name}`),
    send: (f) => new Promise((ok, no) => {
      sent.push(f.name);
      waiting.set(f.name, () => (fail(f.name) ? no(new Error("503")) : ok(`token-${f.name}`)));
    }),
    drop: (t) => void dropped.push(t),
  });
  return { early, sent, dropped, finish: async (n: string) => { waiting.get(`copy-${n}`)!(); await settle(); } };
}

test("a phone photo is sent at 1,600 px on its long side, never enlarged; a light one as it is", () => {
  assert.deepEqual(copySize(4032, 3024, 4e6), { width: 1600, height: 1200 });
  assert.deepEqual(copySize(3024, 4032, 4e6), { width: 1200, height: 1600 });
  assert.equal(copySize(1200, 900, 200_000), null);
  assert.deepEqual(copySize(1200, 900, 5e6), { width: 1200, height: 900 }, "small but heavy: saved again");
  assert.deepEqual(copySize(10_000, 2, 5e6), { width: LONG_SIDE, height: 1 });
  assert.equal(copySize(0, 0, 5e6), null);
});

test("where no copy can be made the photo itself is sent", async () => {
  const f = photo("a.jpg");
  assert.equal(await lighterCopy(f), f);
  const heic = new File(["x"], "a.heic", { type: "image/heic" });
  assert.equal(await lighterCopy(heic), heic, "its place and date are for the server to read");
});

test("photos start when added, two at a time, and Identify gets their tokens in the form's order", async () => {
  const b = bench(), [a, c, d] = ["a", "c", "d"].map(photo);
  b.early.update([a, c, d], ["m"]);
  await settle();
  assert.deepEqual(b.sent, ["copy-a", "copy-c"]);
  await b.finish("c");
  assert.deepEqual(b.sent, ["copy-a", "copy-c", "copy-d"]);
  await b.finish("a");
  await b.finish("d");
  const parts: number[] = [];
  assert.deepEqual(await b.early.tokens([d, a, c], (p) => parts.push(p)), ["token-copy-d", "token-copy-a", "token-copy-c"]);
  assert.equal(parts.at(-1), 1);
});

test("a photo is sent once however often the form changes", async () => {
  const b = bench(), a = photo("a");
  b.early.update([a], ["m"]);
  b.early.update([a], ["m", "other"]);
  await settle();
  assert.deepEqual(b.sent, ["copy-a"]);
});

test("one photo that couldn't go ahead sends them all with Identify, as copies", async () => {
  const b = bench((n) => n === "copy-c"), [a, c] = ["a", "c"].map(photo);
  b.early.update([a, c], ["m"]);
  await settle();
  await b.finish("a");
  await b.finish("c");
  assert.equal(await b.early.tokens([a, c]), null);
  assert.deepEqual((await b.early.copies([a, c])).map((f) => f.name), ["copy-a", "copy-c"]);
  assert.equal(await b.early.tokens([photo("never added")]), null);
  assert.equal(await b.early.tokens([]), null);
});

test("a photo taken out is forgotten on the server, or never sent", async () => {
  const b = bench(), [a, c, d] = ["a", "c", "d"].map(photo);
  b.early.update([a, c, d], ["m"]);
  await settle();
  await b.finish("a");                       // a sent; c on its way; d starting
  b.early.update([], ["m"]);
  await b.finish("c");
  await settle();
  assert.deepEqual(b.dropped.sort(), ["token-copy-a", "token-copy-c"]);
  const e = bench(), many = ["a", "c", "d"].map(photo);
  e.early.update(many, ["m"]);
  await settle();
  e.early.update(many.slice(0, 2), ["m"]);   // d was still waiting its turn
  await e.finish("a");
  await e.finish("c");
  assert.deepEqual(e.sent, ["copy-a", "copy-c"]);
});
