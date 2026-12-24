// Check a list: reading the pasted list, what each row says, and waiting when Vision is busy.
import { test } from "node:test";
import assert from "node:assert/strict";
import {
  adviceFor, checkOne, countRows, listFromQuery, listPath, MAX_LIST, nameFor, parseList, SignedOut,
  type BulkAnswer, type Recommendation,
} from "./checkList";

const rec = (level: "high" | "medium" | "low"): Recommendation =>
  ({ status: "ready", importance: { status: "done", level, basis: "area", reasons: [{ code: "a", text: "First for the county", points: 3 }] } });

const answer = (recommendation: Recommendation, observation: Partial<BulkAnswer["observation"]> = {},
                species = 0.92): BulkAnswer => ({
  observation: { source: "inat", id: "1", url: null, photos: 2, photos_used: 2, excluded_reference: false,
                 left_out_photos: 0, photo: null, ...observation },
  result: { ranks: { species: [{ name: "Mycena pura", score: 1, confidence: species, reference_records: 9 }],
                     genus: [{ name: "Mycena", score: 1, confidence: 0.95, reference_records: 90 }], family: [] },
            photos: 2, gate: null, other_life: null } as unknown as BulkAnswer["result"],
  run: { id: "r", url: "/r/r" }, cached: false, recommendation,
});

test("a pasted list takes numbers and links, in order, each once", () => {
  const got = parseList("123, 456;#789\nhttps://www.inaturalist.org/observations/456?x=1  inat: 12 mo:77\tabc 0");
  assert.deepEqual(got.refs.map((r) => `${r.source}:${r.id}`), ["inat:123", "inat:456", "inat:789", "inat:12", "mo:77"]);
  assert.deepEqual(got.unread, ["abc", "0"]);
  assert.equal(got.repeats, 1);
});

test("a list past the limit says how many were left off", () => {
  const got = parseList(Array.from({ length: MAX_LIST + 3 }, (_, i) => i + 1).join(" "));
  assert.equal(got.refs.length, MAX_LIST);
  assert.equal(got.over, 3);
});

test("the page's address holds its list", () => {
  const { refs } = parseList("123 mo:77");
  assert.equal(listPath(refs), "/check-list?observations=123,mo:77");
  assert.deepEqual(parseList(listFromQuery("?observations=123,mo:77")).refs, refs);
  assert.equal(listFromQuery(""), "");
});

test("a row leads with its level, or says why there is none", () => {
  assert.equal(adviceFor(answer(rec("high"))).level, "high");
  assert.deepEqual(adviceFor(answer(rec("medium"))).reasons, ["First for the county"]);
  assert.match(adviceFor(answer({ status: "no_place" })).text, /shows no place/);
  assert.match(adviceFor(answer({ status: "no_place" }, { excluded_reference: true })).text, /Already DNA-validated/);
  assert.match(adviceFor(answer({ status: "no_place" }, { left_out_photos: 1 })).text, /already on a DNA-validated record/);
  assert.equal(adviceFor(answer({ status: "unavailable" })).retry, "again");
  assert.equal(adviceFor(answer({ status: "no_owner" })).retry, "rerun");
  const more = adviceFor(answer({ status: "ready", importance: { status: "needs_photos", level: null, reasons: [] } }));
  assert.equal(more.level, null);
  assert.match(more.text, /Add more photos/);
});

test("a row's name follows the Identify page's rule", () => {
  assert.deepEqual(nameFor(answer(rec("low"))), { name: "Mycena pura", chance: 0.92, note: null });
  assert.equal(nameFor(answer(rec("low"), {}, 0.6))?.name, "Mycena");
});

test("the counts add up to the list", () => {
  const c = countRows([{ state: "done", answer: answer(rec("high")) }, { state: "done", answer: answer({ status: "no_place" }) },
                       { state: "failed", message: "x" }, { state: "waiting" }, { state: "checking" }]);
  assert.deepEqual(c, { high: 1, medium: 0, low: 0, none: 1, failed: 1, left: 2 });
});

const reply = (status: number, body: unknown = {}, after?: string) =>
  new Response(JSON.stringify(body), { status, headers: after ? { "Retry-After": after } : {} });
const sender = (...replies: (Response | Error)[]) => {
  let n = 0;
  return (async () => { const r = replies[Math.min(n++, replies.length - 1)]; if (r instanceof Error) throw r; return r; }) as typeof fetch;
};
const ref = { source: "inat" as const, id: "1" };
const go = (send: typeof fetch, waits: [number, boolean][] = []) =>
  checkOne(ref, false, new AbortController().signal, (s, l) => waits.push([s, l]), send, async () => {});

test("a busy server, the hourly limit and a dropped connection are waited out", async () => {
  const waits: [number, boolean][] = [];
  const got = await go(sender(reply(503, {}, "10"), reply(429, {}, "120"), new Error("down"), reply(200, { cached: true })), waits);
  assert.equal(got.cached, true);
  assert.deepEqual(waits, [[10, false], [120, true], [5, false]]);
});

test("what waiting won't fix fails the row, and a lost sign-in stops the list", async () => {
  await assert.rejects(go(sender(reply(404, { detail: "iNaturalist has no observation 1" }))), /has no observation 1/);
  await assert.rejects(go(sender(new Error("down"))), /connection dropped/);
  await assert.rejects(go(sender(reply(401))), SignedOut);
});
