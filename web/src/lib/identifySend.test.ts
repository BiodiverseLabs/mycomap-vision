import assert from "node:assert/strict";
import { afterEach, test } from "node:test";
import { api } from "./api";
import type { EarlyPhotos } from "./earlyPhotos";

const real = globalThis.fetch;
afterEach(() => { globalThis.fetch = real; });

const photos = [new File(["a"], "a.jpg"), new File(["b"], "b.jpg")];
const early = (tokens: string[] | null) => ({
  tokens: async () => tokens, copies: async (f: File[]) => f.map((p) => new File(["s"], `copy-${p.name}`)),
}) as unknown as EarlyPhotos;

/** Records each request's form; answers with these statuses in turn. */
function server(...statuses: number[]) {
  const forms: Record<string, string[]>[] = [];
  globalThis.fetch = (async (_url: string, init: RequestInit) => {
    const f = init.body as FormData;
    forms.push({ photos: f.getAll("photos").map((p) => (p as File).name), held: f.getAll("held") as string[],
                 lat: f.getAll("lat") as string[] });
    const status = statuses.shift()!;
    return new Response(status === 200 ? '{"results":[]}' : '{"detail":"no"}', { status });
  }) as typeof fetch;
  return forms;
}
const identify = (e?: EarlyPhotos) =>
  api.identify(photos, ["m/n"], { lat: "40", lng: "-80" }, undefined, undefined, [], undefined, e);

test("photos already sent are named, not sent again", async () => {
  const forms = server(200);
  await identify(early(["t1", "t2"]));
  assert.deepEqual(forms, [{ photos: [], held: ["t1,t2"], lat: ["40"] }]);
});

test("when the server no longer holds them the photos are sent, once, without the old tokens", async () => {
  const forms = server(409, 200);
  await identify(early(["t1", "t2"]));
  assert.deepEqual(forms[1], { photos: ["copy-a.jpg", "copy-b.jpg"], held: [], lat: ["40"] });
  assert.equal(forms.length, 2);
});

test("any other refusal is shown, never hidden behind a second try", async () => {
  const forms = server(401);
  await assert.rejects(identify(early(["t1", "t2"])), { status: 401 });
  assert.equal(forms.length, 1);
});

test("photos that couldn't go ahead are sent with Identify", async () => {
  const forms = server(200);
  await identify(early(null));
  assert.deepEqual(forms[0].photos, ["copy-a.jpg", "copy-b.jpg"]);
});
