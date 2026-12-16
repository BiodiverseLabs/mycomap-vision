import assert from "node:assert/strict";
import { test } from "node:test";
import { isLoadError, rememberSignedIn, signedInBefore } from "./visitor";

const box = () => {
  const m = new Map<string, string>();
  return { getItem: (k: string) => m.get(k) ?? null, setItem: (k: string, v: string) => void m.set(k, v),
           removeItem: (k: string) => void m.delete(k) };
};

test("a browser is a newcomer until someone signs in, and again after Sign out", () => {
  const store = box();
  assert.equal(signedInBefore(store), false);
  rememberSignedIn(true, store);
  assert.equal(signedInBefore(store), true);
  rememberSignedIn(false, store);
  assert.equal(signedInBefore(store), false);
});

test("with storage turned off nothing breaks, and the visitor counts as a newcomer", () => {
  const off = { getItem() { throw new Error("SecurityError"); }, setItem() { throw new Error("SecurityError"); },
                removeItem() { throw new Error("SecurityError"); } };
  assert.equal(signedInBefore(off), false);
  rememberSignedIn(true, off);
});

test("only a page whose code couldn't be fetched offers a reload; any other error is not hidden", () => {
  assert.equal(isLoadError(new TypeError("Failed to fetch dynamically imported module: https://x/assets/Data-1.js")), true);
  assert.equal(isLoadError(new TypeError("error loading dynamically imported module")), true);
  assert.equal(isLoadError(new TypeError("Importing a module script failed.")), true);
  assert.equal(isLoadError(new TypeError("Cannot read properties of undefined")), false);
  assert.equal(isLoadError("no"), false);
});
