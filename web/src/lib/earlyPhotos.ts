/**
 * Photos on their way before "Identify" is pressed (Steve, 2026-12-16). Each photo added is
 * copied at the size Vision needs and sent at once, so the model has usually read it by the
 * time the place and date are filled in. Identify then names the photos by token
 * (heldphotos.py). Whatever goes wrong here costs nothing: the photos go with Identify, as
 * they did before.
 */

/** The longest side sent. Vision's closest specimens then change no more than when the
 *  full-size photo is saved again (60 photos, 2026-12-16); the model itself reads 336 px. */
export const LONG_SIDE = 1600;
export const JPEG_QUALITY = 0.92;
/** A photo already this light goes as it is. */
const LIGHT_BYTES = 600_000;
/** Formats whose place and date this page reads itself (photoPlaceDate.ts), which a copy
 *  loses. Anything else goes whole, for the server to read. */
const COPIED = ["image/jpeg", "image/png", "image/webp"];

/** The copy's size, or null when the photo is small enough as it is. */
export function copySize(width: number, height: number, bytes: number): { width: number; height: number } | null {
  const long = Math.max(width, height);
  if (!(long > 0) || (long <= LONG_SIDE && bytes <= LIGHT_BYTES)) return null;
  const s = Math.min(1, LONG_SIDE / long);
  return { width: Math.max(1, Math.round(width * s)), height: Math.max(1, Math.round(height * s)) };
}

/** A lighter copy of the photo, upright, or the photo itself when a copy wouldn't be lighter
 *  or can't be made in this browser. */
export async function lighterCopy(file: File): Promise<File> {
  if (!COPIED.includes(file.type) || typeof createImageBitmap === "undefined") return file;
  let bitmap: ImageBitmap | undefined, small: ImageBitmap | undefined;
  try {
    // Colours as the file has them: many phones save with a colour profile, which the model
    // has never seen applied. Converting them changed its closest specimen for more photos.
    bitmap = await createImageBitmap(file, { imageOrientation: "from-image", colorSpaceConversion: "none" });
    const size = copySize(bitmap.width, bitmap.height, file.size);
    if (!size) return file;
    small = await createImageBitmap(bitmap, { resizeWidth: size.width, resizeHeight: size.height, resizeQuality: "high" });
    const canvas = document.createElement("canvas");
    Object.assign(canvas, size);
    const ctx = canvas.getContext("2d");
    if (!ctx) return file;
    ctx.fillStyle = "#fff";                        // a see-through PNG: on white, not black
    ctx.fillRect(0, 0, size.width, size.height);
    ctx.drawImage(small, 0, 0, size.width, size.height);
    const blob = await new Promise<Blob | null>((done) => canvas.toBlob(done, "image/jpeg", JPEG_QUALITY));
    canvas.width = canvas.height = 0;              // iOS frees a canvas's memory only then
    return blob && blob.size < file.size ? new File([blob], file.name, { type: "image/jpeg" }) : file;
  } catch {
    return file;
  } finally {
    bitmap?.close();
    small?.close();
  }
}

export interface EarlyDeps {
  copy: (f: File) => Promise<File>;
  /** Sends one photo; its token. */
  send: (f: File, models: string[]) => Promise<string>;
  drop: (token: string) => void;
}

interface Entry { copy: Promise<File>; token: Promise<string | null>; gone: boolean }

/** At most this many photos at once: one uploading while the model reads the one before. */
const AT_ONCE = 2;

export class EarlyPhotos {
  private entries = new Map<File, Entry>();
  private free = AT_ONCE;
  private line: (() => void)[] = [];
  constructor(private deps: EarlyDeps) {}

  /** The photos in the form now: new ones start, and ones taken out are forgotten. */
  update(files: File[], models: string[]) {
    for (const [file, e] of this.entries) {
      if (files.includes(file)) continue;
      e.gone = true;
      this.entries.delete(file);
      void e.token.then((t) => { if (t) this.deps.drop(t); });
    }
    for (const file of files) if (!this.entries.has(file)) this.entries.set(file, this.start(file, models));
  }

  private start(file: File, models: string[]): Entry {
    const turn = this.turn();
    const copy = turn.then(() => (e.gone ? file : this.deps.copy(file)));
    const token = copy
      .then((c) => (e.gone ? null : this.deps.send(c, models)))
      .catch(() => null)
      .finally(() => this.next());
    const e: Entry = { copy, token, gone: false };
    return e;
  }

  private turn(): Promise<void> {
    if (this.free > 0) {
      this.free--;
      return Promise.resolve();
    }
    return new Promise((go) => this.line.push(go));
  }

  private next() {
    const go = this.line.shift();
    if (go) go();
    else this.free++;
  }

  /** For Identify: waits for the photos still on their way, then gives the tokens of all of
   *  them in order, or null when any one isn't held. `onSent`: the share sent so far. */
  async tokens(files: File[], onSent: (fraction: number) => void = () => {}): Promise<string[] | null> {
    const all = files.map((f) => this.entries.get(f));
    if (!files.length || all.some((e) => !e)) return null;
    let done = 0;
    const tokens = await Promise.all(all.map(async (e) => {
      const t = await e!.token;
      onSent(++done / files.length);
      return t;
    }));
    return tokens.every((t): t is string => !!t) ? tokens : null;
  }

  /** The copies to send with Identify when the tokens can't be used. */
  copies(files: File[]): Promise<File[]> {
    return Promise.all(files.map((f) => this.entries.get(f)?.copy ?? this.deps.copy(f)));
  }
}
