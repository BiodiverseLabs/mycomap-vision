/**
 * What this browser remembers about its visitor: only whether someone has signed in here.
 * The Identify page is open to newcomers (Steve, 2026-12-16), while someone who has signed in
 * here before is taken straight through mycomap.org's sign-in when their session ends, as
 * before, without an extra click.
 */
const KEY = "vision-signed-in-before";

export function signedInBefore(store: Pick<Storage, "getItem"> | undefined = globalThis.localStorage): boolean {
  try {
    return store?.getItem(KEY) === "1";
  } catch {
    return false;                         // storage turned off: treated as a newcomer
  }
}

/** Called with who is signed in, and with false at Sign out. */
export function rememberSignedIn(on: boolean, store: Pick<Storage, "setItem" | "removeItem"> | undefined = globalThis.localStorage) {
  try {
    if (on) store?.setItem(KEY, "1");
    else store?.removeItem(KEY);
  } catch { /* storage turned off */ }
}

/** Whether a page failed because its code couldn't be fetched (each browser words it its own way). */
export function isLoadError(e: unknown): boolean {
  return e instanceof Error && /dynamically imported module|Importing a module script failed|Unable to preload CSS/i.test(e.message);
}
