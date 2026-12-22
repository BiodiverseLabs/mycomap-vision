import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { ArrowUpRight } from "lucide-react";
import { ApiError, colorPartsApi, type PartsMask, type PartsPhoto, type PartsQueue, type PartsSaved,
         type PartsState } from "@/lib/api";
import { addClick, addStroke, CHIPS, checkRowText, DRAG_MIN_PX, fillLine, fillPct, fmt, groupLabels, groupNote,
         groupOf, guessLine, guessPixels, hexRgb, photoPoint, reportParam, saveMessage, stepFill, strokePoints, switchGroup, undo,
         type Clicks, type Point } from "@/lib/colorParts";
import { BODY, BTN, CARD, INK, MUTED } from "@/lib/colorPartsStyle";
import { ColorPartsReport } from "./ColorPartsReport";

// Color the parts (Steve, 2026-12-19; docs/color-the-parts.md): the third Human Feedback tab,
// staff only for now. Laid out as the design mockup: the round bar, the photo with Vision's guess
// faintly under it and the tools above it, Skip / guess is right / Done under it, and the part
// buttons, the person's progress and the photo sets on the right. The part buttons follow the
// photo's group (Steve's "Mushroom parts by group" draft): its record's genus picks it, and the
// person can switch it.

const PILL_ON = "border-[#4f7d1c] bg-[#eef7e2] font-bold text-[#2f4d10]";
const GUESS_ALPHA = 105;     // Vision's guess: faint, under the person's colors
const MINE_ALPHA = 150;
const STROKE_SPACING = 0.03;   // a drag's points, about 3% of the photo apart

type Tone = "info" | "good" | "warn";
const WARMING = "Getting SAM ready for this photo (a few seconds)…";
const READY = "Ready. Pick a part on the right, then click it in the photo. The pale colors are Vision's guess; your colors go on top.";

/** A part's mask (white PNG) tinted in its colour, ready to draw over the photo. */
async function tinted(png: string, color: string): Promise<HTMLCanvasElement> {
  const img = new Image();
  await new Promise<void>((ok, bad) => { img.onload = () => ok(); img.onerror = bad; img.src = `data:image/png;base64,${png}`; });
  const c = document.createElement("canvas");
  c.width = img.width; c.height = img.height;
  const x = c.getContext("2d")!;
  x.drawImage(img, 0, 0);
  const d = x.getImageData(0, 0, c.width, c.height);
  const [r, g, b] = hexRgb(color);
  for (let i = 0; i < d.data.length; i += 4) {
    const on = d.data[i] > 127;
    d.data[i] = r; d.data[i + 1] = g; d.data[i + 2] = b; d.data[i + 3] = on ? MINE_ALPHA : 0;
  }
  x.putImageData(d, 0, 0);
  return c;
}

function errorText(e: unknown): string {
  return e instanceof ApiError ? e.message : "Something went wrong; try again.";
}

export function ColorParts() {
  const [set, setSet] = useState("gilled");
  const state = useQuery({ queryKey: ["color-parts", "state", set], queryFn: () => colorPartsApi.state(set) });
  const [queue, setQueue] = useState<PartsQueue | null>(null);
  const [reporting, setReporting] = useState(() => reportParam(location.search));
  const showReport = (on: boolean) => {
    setReporting(on);
    // The address says which is open, so a report can be shared.
    const url = new URL(window.location.href);
    if (on) { url.searchParams.set("tab", "parts"); url.searchParams.set("report", "1"); } else url.searchParams.delete("report");
    window.history.replaceState(null, "", url.toString());
  };
  // Your own observations come first (Steve), when you have any in the set.
  const q: PartsQueue = queue ?? (state.data && state.data.queues.mine > 0 ? "mine" : "unsure");
  if (state.isPending) return <p className="text-sm text-muted-foreground">Loading Color the parts…</p>;
  if (state.error || !state.data) {
    return <p className={BODY} data-testid="parts-error">{errorText(state.error)}</p>;
  }
  if (reporting) return <ColorPartsReport set={set} parts={state.data.parts} onBack={() => showReport(false)} />;
  return <Workbench state={state.data} queue={q} onQueue={setQueue} onSet={(s) => { setQueue(null); setSet(s); }}
                    onReport={() => showReport(true)} />;
}

function Workbench({ state, queue, onQueue, onSet, onReport }: {
  state: PartsState; queue: PartsQueue; onQueue: (q: PartsQueue) => void; onSet: (set: string) => void; onReport: () => void;
}) {
  const qc = useQueryClient();
  const colors = useMemo(() => Object.fromEntries(state.parts.map((p) => [p.code, p.color])), [state]);
  const [photo, setPhoto] = useState<PartsPhoto | null>(null);
  const [empty, setEmpty] = useState<string | null>(null);
  // The photo's group: its buttons, and each part's name as the group says it.
  const [groupCode, setGroupCode] = useState("general");
  const group = groupOf(state.groups, groupCode);
  const labels = useMemo(() => groupLabels(state.parts, group), [state, group]);
  const [part, setPart] = useState(group.buttons[0]?.code ?? "cap");
  const button = group.buttons.find((b) => b.code === part);
  const groups = useRef(state.groups);
  groups.current = state.groups;
  const [clicks, setClicks] = useState<Clicks>({});
  const [history, setHistory] = useState<string[]>([]);
  const [masks, setMasks] = useState<Record<string, HTMLCanvasElement>>({});
  const [ladder, setLadder] = useState<{ part: string; ladder: PartsMask["ladder"] } | null>(null);
  const [showGuess, setShowGuess] = useState(true);
  const [hideAll, setHideAll] = useState(false);
  const [exclude, setExclude] = useState(false);
  const [busy, setBusy] = useState(false);
  const [samReady, setSamReady] = useState(false);
  const [msg, setMsg] = useState<{ text: string; tone: Tone }>({
    text: "Pick a part on the right, then click it in the photo. The pale colors are Vision's guess; your colors go on top.", tone: "info" });
  const [saved, setSaved] = useState<PartsSaved | null>(null);
  const [img, setImg] = useState<HTMLImageElement | null>(null);
  const canvas = useRef<HTMLCanvasElement | null>(null);
  // A press on the photo: a click, or a drag along the part when it moves far enough.
  const press = useRef<{ pts: Point[]; sx: number; sy: number; far: boolean; shift: boolean } | null>(null);
  const [dragPath, setDragPath] = useState<Point[] | null>(null);
  const [expertLayers, setExpertLayers] = useState<{ yours: HTMLCanvasElement[]; expert: HTMLCanvasElement[] } | null>(null);

  const say = (text: string, tone: Tone = "info") => setMsg({ text, tone });

  const load = useCallback(async () => {
    setBusy(true);
    setSaved(null); setExpertLayers(null); setClicks({}); setHistory([]); setMasks({}); setLadder(null);
    setHideAll(false); setSamReady(false); setImg(null);
    try {
      const got = await colorPartsApi.next(state.set, queue);
      setPhoto(got.photo);
      setEmpty(got.photo ? null : got.reason ?? "Nothing left to color here.");
      if (got.photo) {
        const p = got.photo;
        const g = groupOf(groups.current, p.group);
        setGroupCode(g.code);
        setPart(g.buttons[0]?.code ?? "fungus");
        const im = new Image();
        im.onload = () => setImg(im);
        im.src = p.image;
        say(WARMING);
        // SAM's slow first step, while the person looks at the photo.
        colorPartsApi.warm(p.photo_key).then(() => {
          setSamReady(true);
          // Only replace the "getting ready" note, never a save message or a warning.
          setMsg((m) => (m.text === WARMING ? { text: READY, tone: "info" } : m));
        }).catch((e) => say(errorText(e), "warn"));
      }
    } catch (e) {
      say(errorText(e), "warn");
    } finally {
      setBusy(false);
    }
  }, [state.set, queue]);

  /** The photo shows another group: its buttons, and Vision's guess read within it. */
  const onGroup = async (code: string) => {
    if (!photo || code === group.code) return;
    const to = groupOf(state.groups, code);
    const s = switchGroup(clicks, history, to);
    setClicks(s.clicks); setHistory(s.history);
    setMasks((m) => Object.fromEntries(Object.entries(m).filter(([p]) => !s.dropped.includes(p))));
    setLadder((l) => (l && s.dropped.includes(l.part) ? null : l));
    setGroupCode(to.code);
    setPart(to.buttons[0]?.code ?? "fungus");
    say(s.dropped.length
      ? `${to.label} buttons. Your ${s.dropped.map((p) => labels[p] ?? p).join(", ")} colors were taken off: ${to.label} have no such button.`
      : `${to.label} buttons.`, s.dropped.length ? "warn" : "info");
    const key = photo.photo_key;
    try {
      const got = await colorPartsApi.guess(key, to.code);
      setPhoto((p) => (p && p.photo_key === key ? { ...p, guess: got.guess } : p));
    } catch (e) {
      say(errorText(e), "warn");
    }
  };

  useEffect(() => { void load(); }, [load]);

  // The guess layer: one pixel per patch, drawn scaled up and smoothed.
  const guessCanvas = useMemo(() => {
    if (!photo) return null;
    const [rows, cols] = photo.guess.grid;
    const c = document.createElement("canvas");
    c.width = cols; c.height = rows;
    const d = new ImageData(guessPixels(photo.guess, colors, GUESS_ALPHA), cols, rows);
    c.getContext("2d")!.putImageData(d, 0, 0);
    return c;
  }, [photo, colors]);

  // Draw the photo, the guess, the person's colors and their clicks.
  useEffect(() => {
    const cv = canvas.current;
    if (!cv || !img || !photo) return;
    cv.width = img.naturalWidth; cv.height = img.naturalHeight;
    const x = cv.getContext("2d")!;
    x.drawImage(img, 0, 0);
    if (hideAll) return;
    if (showGuess && guessCanvas) {
      x.imageSmoothingEnabled = true;
      x.drawImage(guessCanvas, 0, 0, cv.width, cv.height);
    }
    for (const m of Object.values(masks)) x.drawImage(m, 0, 0, cv.width, cv.height);
    const dot = Math.max(5, Math.round(cv.width / 140));
    const line = (pts: Point[], color: string) => {
      x.lineCap = "round"; x.lineJoin = "round";
      for (const [wid, col] of [[dot * 0.9, "#fff"], [dot * 0.45, color]] as const) {
        x.beginPath();
        pts.forEach(([px, py], i) => (i ? x.lineTo(px * cv.width, py * cv.height) : x.moveTo(px * cv.width, py * cv.height)));
        x.lineWidth = wid; x.strokeStyle = col; x.stroke();
      }
    };
    for (const [p, cs] of Object.entries(clicks)) {
      for (const [cx, cy, lab, , , path] of cs) {
        const X = cx * cv.width, Y = cy * cv.height;
        if (path) {
          line(path, colors[p] ?? "#000");
        } else if (lab === 1) {
          x.beginPath(); x.arc(X, Y, dot, 0, 7); x.fillStyle = "#fff"; x.fill();
          x.lineWidth = dot * 0.6; x.strokeStyle = colors[p] ?? "#000"; x.stroke();
        } else {
          x.lineWidth = dot * 0.7; x.strokeStyle = "#000"; x.beginPath();
          x.moveTo(X - dot, Y - dot); x.lineTo(X + dot, Y + dot); x.moveTo(X + dot, Y - dot); x.lineTo(X - dot, Y + dot); x.stroke();
          x.lineWidth = dot * 0.35; x.strokeStyle = colors[p] ?? "#fff"; x.stroke();
        }
      }
    }
    if (dragPath) line(dragPath, colors[part] ?? "#000");
  }, [img, photo, masks, clicks, showGuess, hideAll, guessCanvas, colors, dragPath, part]);

  /** Ask SAM for a part's mask from its clicks, and keep its Fill ladder. */
  const remask = async (p: string, cs: Clicks[string] | undefined) => {
    if (!photo) return null;
    if (!cs || !cs.length) {
      setMasks((m) => { const n = { ...m }; delete n[p]; return n; });
      setLadder((l) => (l?.part === p ? null : l));
      return null;
    }
    setBusy(true);
    try {
      const got = await colorPartsApi.mask(photo.photo_key, cs);
      const layer = await tinted(got.png, colors[p] ?? "#888");
      setMasks((m) => ({ ...m, [p]: layer }));
      setLadder({ part: p, ladder: got.ladder });
      setSamReady(true);
      return got;
    } catch (e) {
      say(errorText(e), "warn");
      return null;
    } finally {
      setBusy(false);
    }
  };

  const onDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!photo || busy || saved || e.button !== 0) return;
    try { e.currentTarget.setPointerCapture(e.pointerId); } catch { /* keep the drag without it */ }
    const { x, y } = photoPoint(e.clientX, e.clientY, e.currentTarget.getBoundingClientRect());
    press.current = { pts: [[x, y]], sx: e.clientX, sy: e.clientY, far: false, shift: e.shiftKey };
  };

  const onMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const pr = press.current;
    if (!pr) return;
    const { x, y } = photoPoint(e.clientX, e.clientY, e.currentTarget.getBoundingClientRect());
    pr.pts.push([x, y]);
    if (!pr.far && Math.hypot(e.clientX - pr.sx, e.clientY - pr.sy) >= DRAG_MIN_PX) pr.far = true;
    // Cut out stays a click: a drag only colors.
    if (pr.far && !(pr.shift || exclude)) setDragPath(pr.pts.slice());
  };

  const onUp = async () => {
    const pr = press.current;
    press.current = null;
    setDragPath(null);
    if (!pr || !photo || busy || saved) return;
    const cut = pr.shift || exclude;
    const pts = pr.far && !cut ? strokePoints(pr.pts, STROKE_SPACING, 0) : null;
    if (pts) await placeStroke(pts);
    else await placeClick(pr.pts[0][0], pr.pts[0][1], cut);
  };

  const placeStroke = async (pts: Point[]) => {
    const got = addStroke(clicks, part, pts);
    setHideAll(false);
    setClicks(got.clicks);
    setHistory((h) => [...h, part]);
    if (!samReady) say("SAM is reading this photo; the first one takes a few seconds…");
    const m = await remask(part, got.clicks[part]);
    if (m) {
      say(`${labels[part]}: colored along your drag (${m.area.toLocaleString("en-US")} pixels). `
        + "Too little or too much? Press \u2212 or + above.");
    }
  };

  const placeClick = async (x: number, y: number, cut: boolean) => {
    const got = addClick(clicks, part, x, y, cut);
    if ("error" in got) { say(got.error, "warn"); return; }
    setHideAll(false);
    setClicks(got.clicks);
    setHistory((h) => [...h, part]);
    if (!samReady) say("SAM is reading this photo; your first click takes a few seconds…");
    const m = await remask(part, got.clicks[part]);
    if (m) {
      say(cut ? `${labels[part]}: cut that piece out (${m.area.toLocaleString("en-US")} pixels now).`
        : `${labels[part]}: SAM drew its mask (${m.area.toLocaleString("en-US")} pixels). Too little or too much? Press − or + above.`);
    }
  };

  const nudge = async (dir: 1 | -1) => {
    if (!ladder || !clicks[ladder.part]) { say("Click a part first, then use − or + to shrink or grow it.", "warn"); return; }
    const p = ladder.part;
    const s = stepFill(clicks[p], ladder.ladder, dir);
    if ("edge" in s) {
      say(s.edge === "largest" ? "That is as big as SAM goes from this click. Click another spot to add more."
        : "That is as small as it goes. Undo removes it.", "warn");
      return;
    }
    const next = { ...clicks, [p]: s.clicks };
    setClicks(next);
    const m = await remask(p, s.clicks);
    if (m) say(`${labels[p]}: step ${m.ladder.at + 1} of ${m.ladder.rungs.length} (${m.area.toLocaleString("en-US")} pixels).`);
  };

  const onUndo = async () => {
    const u = undo(clicks, history);
    if (!u.part) return;
    setClicks(u.clicks); setHistory(u.history);
    await remask(u.part, u.clicks[u.part]);
    say("Last click removed.");
  };

  const finish = async (accepted: boolean) => {
    if (!photo || busy) return;
    if (!accepted && !Object.keys(clicks).length) {
      say("Nothing colored yet. Click a part, or press “Vision's guess is right”.", "warn");
      return;
    }
    setBusy(true);
    try {
      const s = await colorPartsApi.save({ photo_key: photo.photo_key, clicks, accepted, group: group.code });
      say(saveMessage(s), "good");
      void qc.invalidateQueries({ queryKey: ["color-parts", "state"] });
      if (s.check) {
        setSaved(s);
        const layer = (rec: Record<string, string>) => Promise.all(Object.entries(rec).map(([p, png]) => tinted(png, colors[p] ?? "#888")));
        setExpertLayers({ yours: await layer(s.check.yours), expert: await layer(s.check.expert) });
      } else {
        await load();
        say(saveMessage(s), "good");
      }
    } catch (e) {
      say(errorText(e), "warn");
    } finally {
      setBusy(false);
    }
  };

  const onSkip = async () => {
    if (!photo || busy) return;
    try {
      await colorPartsApi.skip(photo.photo_key);
      await load();
      say("Skipped. Here's the next photo.");
    } catch (e) {
      say(errorText(e), "warn");
    }
  };

  const round = state.round;
  const set = state.sets.find((s) => s.code === state.set);
  const pct = (n: number, d: number) => `${Math.min(100, Math.round((n / Math.max(d, 1)) * 100))}%`;
  const check = state.me.check;
  const toneBg = msg.tone === "good" ? "bg-[#eef7e2]" : msg.tone === "warn" ? "bg-[#fdf3e4]" : "bg-[#faf7f3]";

  return (
    <div className="space-y-5" data-testid="color-parts">
      <section aria-label="Training round" className={`${CARD} flex flex-wrap items-center gap-x-7 gap-y-3 bg-[#fffdf9] px-5 py-4`}>
        <div className="min-w-0 flex-[1_1_420px]">
          <div className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
            <h2 className={`font-display text-lg font-bold ${INK}`}>Training round {round.number}: {set?.label ?? state.set}</h2>
            <span className={`text-sm ${MUTED}`}>
              {round.colored.toLocaleString("en-US")} of {round.target.toLocaleString("en-US")} photos colored · Vision retrains when the round fills
            </span>
            <span className="rounded-full bg-[#fdf3e4] px-2 py-0.5 text-xs font-semibold text-[#6b4206]">Staff preview</span>
          </div>
          <div role="progressbar" aria-label="Round progress" aria-valuemin={0} aria-valuemax={round.target} aria-valuenow={round.colored}
               className="mt-2.5 h-3.5 overflow-hidden rounded-full bg-[#eee6dc]">
            <div className="h-full rounded-full bg-[#6a9e2a]" style={{ width: pct(round.colored, round.target) }} />
          </div>
        </div>
        <div className="flex flex-wrap gap-6">
          <Stat n={round.people} label={round.people === 1 ? "person helping" : "people helping"} />
          <Stat n={set?.photos ?? 0} label="photos in this set" />
        </div>
        <button type="button" className={BTN} onClick={onReport} data-testid="parts-open-report">
          {round.reports.length ? `Round ${Math.max(...round.reports)} report` : "Round report"}
        </button>
      </section>

      <div className="flex flex-wrap items-start gap-5">
        <section aria-label="Color this photo" className={`${CARD} min-w-0 flex-[999_1_620px] overflow-hidden`}>
          <div role="group" aria-label="Which photos to color"
               className="flex flex-wrap items-center gap-x-2.5 gap-y-2 border-b border-[#efe7dd] bg-[#faf7f3] px-4 py-3 dark:bg-muted/30">
            <span className={`text-xs font-bold tracking-wide ${MUTED}`}>COLOR FROM</span>
            {(["mine", "unsure"] as PartsQueue[]).map((k) => (
              <button key={k} type="button" aria-pressed={queue === k} onClick={() => onQueue(k)}
                      className={`${BTN} ${queue === k ? PILL_ON : ""}`} data-testid={`parts-queue-${k}`}>
                {k === "mine" ? "Your own observations" : "Photos Vision is least sure about"}
                <span className={`font-normal ${MUTED}`}> · {state.queues[k].toLocaleString("en-US")}</span>
              </button>
            ))}
            <span className={`flex-[1_1_260px] text-[13px] leading-snug ${BODY}`}>
              {queue === "mine" ? "Your own photos come first. Once colored, Vision's guesses on your records improve at the next retrain."
                : "Photos Vision is least sure about teach it the most per minute."}
            </span>
          </div>

          {empty && <p className={`px-4 py-6 ${BODY}`} data-testid="parts-empty">{empty}</p>}
          {photo && (
            <>
              <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2 border-b border-[#efe7dd] px-4 py-3">
                <div>
                  <div className={`font-display text-lg font-bold ${INK}`}><em>{photo.name}</em></div>
                  <div className={`text-[13px] ${MUTED}`}>
                    {photo.queue === "mine" ? "Your observation" : "Picked because Vision is least sure about it"}
                    {photo.observation_url && (
                      <> · <a href={photo.observation_url} target="_blank" rel="noopener"
                              className="inline-flex items-center gap-0.5 text-myco-green hover:underline">
                        open the observation <ArrowUpRight className="h-3 w-3" aria-hidden /></a></>
                    )}
                  </div>
                </div>
                <div role="group" aria-label="Tools" className="flex flex-wrap items-center gap-1.5">
                  <span className={`text-[13px] ${MUTED}`}>Fill:</span>
                  <button type="button" className={`${BTN} min-w-[40px] text-xl font-bold leading-none`} onClick={() => nudge(-1)}
                          disabled={busy || !!saved} aria-label="Shrink the last part you colored" data-testid="parts-shrink">&minus;</button>
                  <span aria-live="polite" className={`inline-flex min-w-[76px] flex-col items-center gap-1 text-xs ${INK}`}>
                    {fillLine(ladder?.ladder ?? null)}
                    <span className="block h-[5px] w-16 overflow-hidden rounded bg-[#eadfd3]">
                      <span className="block h-full bg-[#6a9e2a]" style={{ width: `${fillPct(ladder?.ladder ?? null)}%` }} />
                    </span>
                  </span>
                  <button type="button" className={`${BTN} min-w-[40px] text-xl font-bold leading-none`} onClick={() => nudge(1)}
                          disabled={busy || !!saved} aria-label="Grow the last part you colored" data-testid="parts-grow">+</button>
                  <button type="button" className={BTN} onClick={onUndo} disabled={busy || !history.length || !!saved}>Undo</button>
                  <button type="button" className={`${BTN} ${exclude ? PILL_ON : ""}`} aria-pressed={exclude}
                          onClick={() => setExclude((v) => !v)} title="Or hold Shift while you click">Cut out</button>
                  <button type="button" className={`${BTN} ${showGuess ? PILL_ON : ""}`} aria-pressed={showGuess}
                          onClick={() => { setShowGuess((v) => !v); setHideAll(false); }}>
                    Vision's guess: {showGuess ? "shown" : "hidden"}
                  </button>
                  <button type="button" className={`${BTN} ${hideAll ? PILL_ON : ""}`} aria-pressed={hideAll}
                          onClick={() => { setHideAll((v) => !v); say(hideAll ? "Colors back on." : "All colors hidden, so you see just the photo. Press Show colors, or click a part, to bring them back."); }}>
                    {hideAll ? "Show colors" : "Hide all colors"}
                  </button>
                </div>
              </div>

              <div className="relative bg-[#1d1a17]">
                <canvas ref={canvas} onPointerDown={onDown} onPointerMove={onMove} onPointerUp={onUp}
                        onPointerCancel={() => { press.current = null; setDragPath(null); }}
                        data-testid="parts-photo" style={{ touchAction: "none" }}
                        aria-label="The photo. Click a part, or drag along it, to color it with the part picked on the right."
                        className={`mx-auto block h-auto max-h-[62vh] w-auto max-w-full ${busy ? "cursor-progress" : "cursor-crosshair"}`} />
                {!img && <div className="flex h-72 items-center justify-center text-sm text-white/70">Loading the photo…</div>}
              </div>

              <div role="status" className={`border-b border-[#efe7dd] px-4 py-2.5 text-sm text-[#3f3024] ${toneBg}`} data-testid="parts-status">
                {msg.text}
              </div>

              {saved?.check && <CheckResult saved={saved} img={img} layers={expertLayers} onNext={() => { void load(); }} />}

              {showGuess && !saved && (
                <p className={`px-4 pt-3 text-sm ${BODY}`} data-testid="parts-guess-line">
                  {guessLine(photo.guess, labels)} <span className={MUTED}>(part detector {photo.guess.model})</span>
                </p>
              )}

              {!saved && (
                <div className="flex flex-wrap items-center justify-end gap-2 px-4 py-3.5">
                  <button type="button" className={BTN} onClick={onSkip} disabled={busy} data-testid="parts-skip">Skip photo</button>
                  <button type="button" onClick={() => finish(true)} disabled={busy} data-testid="parts-accept"
                          className="min-h-[38px] rounded-lg border border-[#6a9e2a] bg-white px-3.5 py-2 text-sm font-semibold text-[#3b5e14] disabled:opacity-50">
                    Vision's guess is right
                  </button>
                  <button type="button" onClick={() => finish(false)} disabled={busy} data-testid="parts-done"
                          className="min-h-[38px] rounded-lg bg-[#4f7d1c] px-4 py-2 text-sm font-bold text-white disabled:opacity-50">
                    Done · next photo
                  </button>
                </div>
              )}
            </>
          )}
        </section>

        <aside className="flex min-w-0 flex-[1_1_300px] flex-col gap-4">
          <section aria-label="Parts" className={`${CARD} p-4`}>
            <h2 className={`mb-1 font-display text-base font-bold ${INK}`}>1. Pick a part · 2. Click it in the photo</h2>
            <p className={`mb-3 text-[13px] ${MUTED}`}>One click is usually enough: the mask follows the part's edge. A thin or see-through stem: drag along it. Not sure what it is? Use "Not sure".</p>
            <label className={`mb-1 flex flex-wrap items-center gap-2 text-sm font-semibold ${INK}`}>
              Buttons for
              <select value={group.code} onChange={(e) => { void onGroup(e.target.value); }} disabled={!photo || busy || !!saved}
                      data-testid="parts-group"
                      className="min-h-[36px] flex-1 rounded-lg border border-[#d6c8b7] bg-white px-2 text-sm font-normal dark:border-border dark:bg-background">
                {state.groups.map((g) => <option key={g.code} value={g.code}>{g.label}</option>)}
              </select>
            </label>
            {photo && (
              <p className={`mb-3 text-[12.5px] leading-snug ${MUTED}`} data-testid="parts-group-note">
                {groupNote(photo.genus, photo.group, group, state.groups)}
              </p>
            )}
            <div className="grid grid-cols-2 gap-1.5">
              {group.buttons.map((p) => (
                <button key={p.code} type="button" aria-pressed={part === p.code} onClick={() => setPart(p.code)}
                        data-testid={`parts-button-${p.code}`} title={p.what}
                        className={`flex min-h-[44px] items-center gap-2 rounded-lg border-2 px-2.5 py-2 text-left text-sm ${INK} ${
                          part === p.code ? "border-[#4a3728] bg-[#f6f1eb] font-bold dark:border-foreground dark:bg-muted" : "border-[#e7ddd1] bg-white dark:border-border dark:bg-background"}`}>
                  <span className="h-3.5 w-3.5 flex-none rounded" style={{ background: p.color }} />{p.label}
                </button>
              ))}
            </div>
            {button && (
              <p className={`mt-2 text-[13px] leading-snug ${BODY}`} data-testid="parts-what">
                <strong>{button.label}:</strong> {button.what.charAt(0).toLowerCase() + button.what.slice(1)}.
              </p>
            )}
            <details className={`mt-3 text-[13px] ${BODY}`}>
              <summary className="cursor-pointer font-semibold">How to color</summary>
              <ul className="mt-2 space-y-1 leading-snug">
                {group.buttons.map((b) => <li key={b.code}><strong>{b.label}:</strong> {b.what}.</li>)}
              </ul>
              <p className="mt-2 leading-snug">
                Leave the ground and hands uncolored. If a mask takes too much or too little, press &minus; or + to
                shrink or grow it. A thin or see-through stem: drag along it from the cap down, and each point along
                your drag is colored. Shift-click (or Cut out) cuts a piece out of the part you're on.
              </p>
            </details>
          </section>

          <section aria-label="Your progress" className={`${CARD} p-4`}>
            <h2 className={`mb-3 font-display text-base font-bold ${INK}`}>Your help this round</h2>
            <div className="grid grid-cols-2 gap-2 text-center">
              <Tile n={state.me.photos} label="photos" />
              <Tile n={state.me.missed_parts} label="parts Vision missed" />
            </div>
            <p className={`mt-3 text-[13px] leading-snug ${BODY}`} data-testid="parts-check-line">
              {check.score == null ? "No check photos yet. About 1 photo in 10 has a known answer from MycoMap staff."
                : <>Check photos: you matched <strong>{fmt(check.matched)} of {check.total}</strong> parts ({Math.round(check.score * 100)}%).
                  {check.full ? " Your colors count fully." : " Under 90%, so your colors count for less until it's back up."}</>}
            </p>
          </section>

          <section aria-label="Groups" className={`${CARD} p-4`}>
            <h2 className={`mb-2.5 font-display text-base font-bold ${INK}`}>Photo sets</h2>
            <ul className="flex flex-col gap-2 text-sm">
              {state.sets.map((s) => (
                <li key={s.code} className="flex justify-between gap-3">
                  <span className={INK}>
                    {s.code === state.set ? <><strong>{s.label}</strong> · coloring now</>
                      : s.open ? <button type="button" className="text-left text-myco-green hover:underline" onClick={() => onSet(s.code)}
                                         data-testid={`parts-set-${s.code}`}>{s.label}</button>
                      : s.label}
                  </span>
                  <span className={MUTED}>{s.open ? `${s.photos.toLocaleString("en-US")} photos` : `${s.check_photos} check photos ready · opens later`}</span>
                </li>
              ))}
            </ul>
          </section>
        </aside>
      </div>
    </div>
  );
}

function Stat({ n, label }: { n: number; label: string }) {
  return (
    <div>
      <div className={`font-display text-2xl font-bold ${INK}`}>{n.toLocaleString("en-US")}</div>
      <div className={`text-[13px] ${MUTED}`}>{label}</div>
    </div>
  );
}

function Tile({ n, label }: { n: number; label: string }) {
  return (
    <div className="rounded-lg bg-[#f6f1eb] px-1 py-2.5 dark:bg-muted">
      <div className={`font-display text-2xl font-bold ${INK}`}>{n.toLocaleString("en-US")}</div>
      <div className={`text-xs ${MUTED}`}>{label}</div>
    </div>
  );
}

/** After Done on a check photo: the person's colors beside the expert's, and each part's result. */
function CheckResult({ saved, img, layers, onNext }: {
  saved: PartsSaved; img: HTMLImageElement | null;
  layers: { yours: HTMLCanvasElement[]; expert: HTMLCanvasElement[] } | null; onNext: () => void;
}) {
  const c = saved.check!;
  return (
    <section aria-label="Check photo results" className="flex flex-col gap-3 border-b border-[#efe7dd] bg-[#fbfdf7] px-4 py-4 dark:bg-muted/20"
             data-testid="parts-check">
      <div>
        <h3 className={`font-display text-[17px] font-bold ${INK}`}>That was a check photo. Here's how an expert colored it.</h3>
        <p className={`mt-1 text-[13px] ${MUTED}`}>
          About 1 photo in 10 has a known answer from MycoMap staff. You matched <strong>{fmt(c.matched)} of {c.total} parts</strong>.
        </p>
      </div>
      <div className="grid grid-cols-2 gap-2.5">
        <Overlay img={img} layers={layers?.yours ?? []} caption="Yours" />
        <Overlay img={img} layers={layers?.expert ?? []} caption="The expert's" />
      </div>
      <ul className="flex flex-col gap-2">
        {c.rows.map((r) => (
          <li key={r.part} className="grid grid-cols-[96px_1fr] items-start gap-2.5 text-sm leading-snug">
            <span className="rounded-md px-2 py-0.5 text-center text-[13px] font-bold"
                  style={{ background: CHIPS[r.result].bg, color: CHIPS[r.result].ink }}>{CHIPS[r.result].label}</span>
            <span className={INK}><strong>{r.label}</strong> · {checkRowText(r)}.{r.tip && <span className={BODY}> {r.tip}</span>}</span>
          </li>
        ))}
      </ul>
      <div>
        <button type="button" onClick={onNext} data-testid="parts-next"
                className="rounded-lg bg-[#4f7d1c] px-4 py-2.5 font-bold text-white">Next photo</button>
      </div>
    </section>
  );
}

function Overlay({ img, layers, caption }: { img: HTMLImageElement | null; layers: HTMLCanvasElement[]; caption: string }) {
  const ref = useRef<HTMLCanvasElement | null>(null);
  useEffect(() => {
    const cv = ref.current;
    if (!cv || !img) return;
    cv.width = img.naturalWidth; cv.height = img.naturalHeight;
    const x = cv.getContext("2d")!;
    x.drawImage(img, 0, 0);
    for (const l of layers) x.drawImage(l, 0, 0, cv.width, cv.height);
  }, [img, layers]);
  return (
    <figure className="m-0">
      <canvas ref={ref} className="block h-auto w-full rounded-lg" aria-label={`${caption} colors`} />
      <figcaption className={`mt-1 text-[13px] ${MUTED}`}>{caption}</figcaption>
    </figure>
  );
}
