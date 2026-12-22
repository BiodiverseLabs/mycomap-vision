import { useEffect, useMemo, useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { ArrowUpRight } from "lucide-react";
import { ApiError, colorPartsApi, type PartButton, type PartsReport, type PartsReportPicture,
         type PartsReportRow, type PartsRoundNow } from "@/lib/api";
import { fixesLine, guessPixels, nextLine, pct, pictureLine, reportDate, reportHeadline, scoredLine, VERDICTS,
         weightLine } from "@/lib/colorParts";
import { BODY, BTN, CARD, INK, MUTED } from "@/lib/colorPartsStyle";

// The round report (docs/color-the-parts.md, "Retrain and round report"; Steve, 2026-12-21): what
// a round of coloring changed, every figure from the retrain's own report file. Before any round
// is finished it says so and shows how far this one is.

const HEAT_ALPHA = 150;

export function ColorPartsReport({ set, parts, onBack }: { set: string; parts: PartButton[]; onBack: () => void }) {
  const [round, setRound] = useState<number | undefined>(undefined);
  const q = useQuery({ queryKey: ["color-parts", "report", set, round ?? "last"], queryFn: () => colorPartsApi.report(set, round) });
  const back = <button type="button" onClick={onBack} className={BTN} data-testid="parts-report-back">Back to coloring</button>;
  if (q.isPending) return <p className="text-sm text-muted-foreground">Loading the round report…</p>;
  if (q.error || !q.data) {
    return <div className="space-y-3"><p className={BODY}>{q.error instanceof ApiError ? q.error.message : "The report could not be loaded."}</p>{back}</div>;
  }
  const { report, rounds, now } = q.data;
  return (
    <div className="space-y-6" data-testid="parts-report">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-2">
          {rounds.length > 1 && rounds.map((n) => (
            <button key={n} type="button" className={BTN} aria-pressed={report?.round === n} onClick={() => setRound(n)}>Round {n}</button>
          ))}
        </div>
        {back}
      </div>
      {report ? <Report r={report} parts={parts} /> : <NoReport now={now} />}
      <HowItWorks />
    </div>
  );
}

function NoReport({ now }: { now: PartsRoundNow }) {
  return (
    <section className={`${CARD} px-5 py-6`} data-testid="parts-report-empty">
      <h2 className={`font-display text-xl font-bold ${INK}`}>No round is finished yet</h2>
      <p className={`mt-2 max-w-2xl text-[15px] leading-relaxed ${BODY}`}>
        Round {now.number} has {now.colored.toLocaleString("en-US")} {now.colored === 1 ? "photo" : "photos"} colored
        so far{now.people > 0 && <> by {now.people} {now.people === 1 ? "person" : "people"}</>}. After Vision
        retrains on them, this page shows what changed: how often it names each part right before and after, and the
        same photos side by side.
      </p>
    </section>
  );
}

function HowItWorks() {
  const steps = [
    ["1 · Color", "Everyone colors", "Your own observations first, then the photos Vision is least sure about."],
    ["2 · Check", "Hidden check photos", "About 1 photo in 10 has a known answer. A person's check score sets how much their colors count."],
    ["3 · Retrain", "Vision learns", "A new part detector is trained on the round. Some photos are held back, so it can be tested on ones it never saw."],
    ["4 · Report", "See what changed", "Before and after for every part. The new detector goes into use only if staff approve it."],
  ];
  return (
    <section aria-labelledby="parts-how">
      <h2 id="parts-how" className={`mb-3 font-display text-lg font-bold ${INK}`}>How a training round works</h2>
      <ol className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        {steps.map(([n, t, d]) => (
          <li key={n} className={`${CARD} p-4`}>
            <div className="text-[13px] font-bold text-[#4f7d1c] dark:text-[#9ccc5a]">{n}</div>
            <h3 className={`my-1 font-display text-base font-bold ${INK}`}>{t}</h3>
            <p className={`text-sm leading-snug ${BODY}`}>{d}</p>
          </li>
        ))}
      </ol>
    </section>
  );
}

function Report({ r, parts }: { r: PartsReport; parts: PartButton[] }) {
  const colors = useMemo(() => Object.fromEntries(parts.map((p) => [p.code, p.color])), [parts]);
  return (
    <div className="space-y-5">
      <header>
        {r.test && (
          <p className="mb-3 rounded-lg border border-[#d9a441] bg-[#fdf3e4] px-4 py-2.5 text-sm font-semibold text-[#6b4206]" data-testid="parts-report-test">
            Test data. These colors were made up to try the report out; no one colored these photos.
          </p>
        )}
        <div className={`text-sm font-semibold ${MUTED}`}>Round {r.round} · {r.set_label} · {reportDate(r.made_at)}</div>
        <h2 className={`mt-1 max-w-4xl font-display text-2xl font-bold ${INK}`} data-testid="parts-report-headline">{reportHeadline(r)}</h2>
        <p className={`mt-2 max-w-3xl text-[15px] leading-relaxed ${BODY}`}>
          {r.colored.toLocaleString("en-US")} {r.colored === 1 ? "photo" : "photos"} colored by {r.people} {r.people === 1 ? "person" : "people"}. {weightLine(r.trust)}{" "}
          {r.in_use ? "The new detector is the one in use now." : "The new detector is not in use: staff decide whether it replaces the current one."}
        </p>
      </header>

      <section aria-labelledby="parts-scores" className={`${CARD} p-5`}>
        <h3 id="parts-scores" className={`font-display text-lg font-bold ${INK}`}>How often Vision names the right part</h3>
        <p className={`mt-1 max-w-3xl text-sm leading-snug ${MUTED}`}>{scoredLine(r)}</p>
        <div className="mt-3 flex flex-wrap gap-x-5 gap-y-1 text-[13px]">
          <Key className="bg-[#b9d98f]" label="Before" /><Key className="bg-[#4f7d1c]" label="After" />
        </div>
        <ul className="mt-2 divide-y divide-[#efe7dd] dark:divide-border">
          {r.parts.map((p) => <PartRow key={p.part} row={p} />)}
          <PartRow row={{ ...r.overall, part: "all", label: "All parts", color: null }} />
        </ul>
        {r.other_sets.length > 0 && (
          <div className="mt-4 border-t border-[#e0d4c5] pt-3 dark:border-border">
            <h4 className={`text-sm font-bold ${INK}`}>Did it get worse at anything else?</h4>
            <ul className={`mt-1 space-y-1 text-sm ${BODY}`}>
              {r.other_sets.map((s) => (
                <li key={s.set} className="flex flex-wrap items-center gap-x-2.5 gap-y-1">
                  <span>{s.label}: {pct(s.before)} before, {pct(s.after)} after, at {s.squares.toLocaleString("en-US")} spots on {s.photos} photos</span>
                  <Chip verdict={s.verdict} />
                </li>
              ))}
            </ul>
          </div>
        )}
      </section>

      <section aria-labelledby="parts-pictures" className={`${CARD} p-5`}>
        <h3 id="parts-pictures" className={`font-display text-lg font-bold ${INK}`}>The same photos, before and after</h3>
        {r.pictures.length ? (
          <>
            <p className={`mb-4 mt-1 max-w-3xl text-sm leading-snug ${MUTED}`}>
              Vision's real guesses on photos held back from training. Picked where the answer changed most, in both
              directions: best change first, then the worst.
            </p>
            <div className="space-y-6">{r.pictures.map((p) => <Picture key={p.photo_key} p={p} colors={colors} />)}</div>
            <ul className={`mt-4 flex flex-wrap gap-x-4 gap-y-1 text-[13px] ${BODY}`}>
              {r.parts.map((p) => <li key={p.part}><Key style={{ background: colors[p.part] }} label={p.label} /></li>)}
              <li><Key style={{ background: colors.fungus }} label="Fungus, part unsure" /></li>
            </ul>
          </>
        ) : <p className={`mt-1 text-sm ${BODY}`}>None of this round's photos was held back with colors to compare against.</p>}
      </section>

      <div className="grid gap-5 md:grid-cols-2">
        <section aria-labelledby="parts-you" className={`${CARD} p-5`}>
          <h3 id="parts-you" className={`font-display text-lg font-bold ${INK}`}>Your part</h3>
          <p className={`mt-1 text-[15px] leading-relaxed ${BODY}`} data-testid="parts-report-you">
            {r.you ? <>You colored {r.you.photos} {r.you.photos === 1 ? "photo" : "photos"}. {fixesLine("you", r.you.fixes)}</>
              : "You didn't color any photos in this round."}
          </p>
        </section>
        <section aria-labelledby="parts-all" className={`${CARD} p-5`}>
          <h3 id="parts-all" className={`font-display text-lg font-bold ${INK}`}>Everyone's fixes</h3>
          <p className={`mt-1 text-[15px] leading-relaxed ${BODY}`}>{fixesLine("everyone", r.fixes)}</p>
        </section>
      </div>

      {r.next && (
        <p className={`max-w-3xl border-t border-[#eadfd3] pt-4 text-base leading-relaxed dark:border-border ${INK}`} data-testid="parts-report-next">
          <strong>Next round: {r.next.label}.</strong> {nextLine(r.next)}
        </p>
      )}
    </div>
  );
}

function Key({ label, className = "", style }: { label: string; className?: string; style?: React.CSSProperties }) {
  return <span className={`inline-flex items-center gap-1.5 ${BODY}`}><span className={`h-3 w-3 rounded-sm ${className}`} style={style} aria-hidden />{label}</span>;
}

function Chip({ verdict }: { verdict: PartsReportRow["verdict"] }) {
  const v = VERDICTS[verdict];
  return <span className="whitespace-nowrap rounded-md px-2 py-0.5 text-[13px] font-bold" style={{ background: v.bg, color: v.ink }}>{v.label}</span>;
}

function Bar({ v, className }: { v: number | null; className: string }) {
  return <span className="block h-2.5 overflow-hidden rounded bg-[#f3ede6] dark:bg-muted">
    <span className={`block h-full rounded ${className}`} style={{ width: `${Math.round((v ?? 0) * 100)}%` }} /></span>;
}

/** One part: before and after, whether that is a real change, and the five-way check under it. */
function PartRow({ row }: { row: PartsReportRow }) {
  const cb = row.called_before, ca = row.called_after;
  return (
    <li className="grid gap-x-5 gap-y-2 py-3 md:grid-cols-[150px_minmax(0,1fr)_minmax(0,1.5fr)]" data-testid={`parts-report-row-${row.part}`}>
      <div className={`flex items-center gap-2 font-semibold ${INK}`}>
        {row.color && <span className="h-3.5 w-3.5 flex-none rounded" style={{ background: row.color }} aria-hidden />}{row.label}
      </div>
      <div className="space-y-1 self-center" aria-hidden>
        <Bar v={row.before} className="bg-[#b9d98f]" /><Bar v={row.after} className="bg-[#4f7d1c]" />
      </div>
      <div className={`text-sm leading-snug ${BODY}`}>
        <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1">
          <strong className={`tabular-nums ${INK}`}>{pct(row.before)} → {pct(row.after)}</strong>
          <Chip verdict={row.verdict} />
          <span className={MUTED}>{row.squares.toLocaleString("en-US")} {row.squares === 1 ? "spot" : "spots"} on {row.photos} {row.photos === 1 ? "photo" : "photos"}</span>
        </div>
        {cb && ca && (cb.squares > 0 || ca.squares > 0) && (
          <div className={`mt-1 ${MUTED}`}>When it says {row.label}, it's right: {pct(cb.right)} → {pct(ca.right)} of squares</div>
        )}
        {row.cross.photos > 0 && (
          <div className={`mt-1 flex flex-wrap items-center gap-x-2 ${MUTED}`}>
            Five-way check: {pct(row.cross.before)} → {pct(row.cross.after)} on {row.cross.photos} {row.cross.photos === 1 ? "photo" : "photos"}
            <span className="font-semibold">({VERDICTS[row.cross.verdict].label.toLowerCase()})</span>
          </div>
        )}
      </div>
    </li>
  );
}

function Picture({ p, colors }: { p: PartsReportPicture; colors: Record<string, string> }) {
  return (
    <div data-testid="parts-report-picture">
      <div className={`mb-2 text-sm ${BODY}`}>
        <em className={`font-semibold ${INK}`}>{p.name}</em> · {pictureLine(p)}
        {p.observation_url && <> · <a href={p.observation_url} target="_blank" rel="noopener" className="inline-flex items-center gap-0.5 text-myco-green hover:underline">
          open the observation <ArrowUpRight className="h-3 w-3" aria-hidden /></a></>}
      </div>
      <div className="grid max-w-4xl grid-cols-2 gap-3">
        <Heat p={p} labels={p.before} colors={colors} caption="Before" />
        <Heat p={p} labels={p.after} colors={colors} caption="After" />
      </div>
    </div>
  );
}

/** The photo with a detector's answer over it: one colour per square, smoothed as on the tab. */
function Heat({ p, labels, colors, caption }: { p: PartsReportPicture; labels: number[]; colors: Record<string, string>; caption: string }) {
  const ref = useRef<HTMLCanvasElement | null>(null);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    let live = true;
    const im = new Image();
    im.onerror = () => { if (live) setFailed(true); };
    im.onload = () => {
      const cv = ref.current;
      if (!live || !cv) return;
      cv.width = im.naturalWidth; cv.height = im.naturalHeight;
      const x = cv.getContext("2d")!;
      x.drawImage(im, 0, 0);
      const [rows, cols] = p.grid;
      const c = document.createElement("canvas");
      c.width = cols; c.height = rows;
      c.getContext("2d")!.putImageData(new ImageData(guessPixels({ grid: p.grid, labels }, colors, HEAT_ALPHA), cols, rows), 0, 0);
      x.imageSmoothingEnabled = true;
      x.drawImage(c, 0, 0, cv.width, cv.height);
    };
    im.src = p.image;
    return () => { live = false; };
  }, [p, labels, colors]);
  return (
    <figure className="m-0 min-w-0">
      {failed ? <div className={`rounded-lg bg-[#f3ede6] p-6 text-sm ${MUTED}`}>The photo could not be loaded.</div>
        : <canvas ref={ref} role="img" aria-label={`${p.name}: Vision's guess ${caption.toLowerCase()} the retrain`} className="block h-auto max-h-[420px] w-auto max-w-full rounded-lg" />}
      <figcaption className={`mt-1 text-[13px] ${MUTED}`}>{caption}</figcaption>
    </figure>
  );
}
