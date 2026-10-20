import assert from "node:assert/strict";
import { test } from "node:test";
import { isRunPath, keptLine, runIdFrom, runPath, runPhotos } from "./runLink";
import { mustSignIn } from "./research";

const ID = "Hql9fOB7-987lWJy";

test("a run's link is /r/ and its 16-character id, and nothing else counts as one", () => {
  assert.equal(runPath(ID), `/r/${ID}`);
  assert.equal(runIdFrom(`/r/${ID}`), ID);
  for (const path of ["/r/short", `/r/${ID}/x`, `/r/${ID}x`, "/r/", "/", `/x/r/${ID}`, `/r/${ID.slice(0, 15)}!`]) {
    assert.equal(isRunPath(path), false, path);
  }
});

test("a signed-out visitor opening a run's link is not sent to sign in; elsewhere they still are", () => {
  const visitor = { signin: "all" as const, user: null };
  assert.equal(mustSignIn(visitor, `/r/${ID}`), false);
  assert.equal(mustSignIn(visitor, "/"), true);
  assert.equal(mustSignIn(visitor, `/r/${ID}/more`), true);
});

test("an upload's run shows its own copies; an observation's shows the source's photos", () => {
  assert.deepEqual(runPhotos({ id: ID, kind: "photos", photos: 2 }),
                   [`/api/runs/${ID}/photos/0.jpg`, `/api/runs/${ID}/photos/1.jpg`]);
  assert.deepEqual(runPhotos({ id: ID, kind: "observation", photos: 0,
                               observation: { photos_shown: ["https://x/1.jpg", null] } }),
                   ["https://x/1.jpg", ""]);
});

test("the page says plainly that an upload's photos are kept, and until when", () => {
  const day = (iso: string) => iso.slice(0, 10);
  const line = keptLine("photos", "2027-10-20T22:38:48Z", day);
  assert.match(line, /keeps it, with smaller copies of your photos/);
  assert.match(line, /until 2027-10-20, or until you delete it/);
  assert.match(keptLine("observation", "2027-10-20T22:38:48Z", day), /kept until 2027-10-20/);
  // Kept until deleted (MV_RUN_DAYS=0): no date is promised.
  assert.match(keptLine("photos", null), /until you delete it\./);
  assert.doesNotMatch(keptLine("photos", null), /\d{4}/);
});

test("a run whose photo copies were removed for space shows placeholders, not broken images", () => {
  assert.deepEqual(runPhotos({ id: ID, kind: "photos", photos: 0, photos_removed: 2 }), ["", ""]);
});
