// The context panel under a run's answer (Steve, 2026-11-29, layout B): on the left, which
// number DNA-validated MycoMap record the find would be for the top species, and how near
// its known records are; on the right, the collection recommendation (everyone who can see
// the run sees it: Steve, 2026-11-30); below, the runner-up's numbers. Shown only when mycomap.org has something to say.
import { useQuery } from "@tanstack/react-query";
import { ArrowDown, ArrowUp, Award, Camera, Dna, MapPin, Minus } from "lucide-react";
import { contextApi, type IdentifyResult } from "@/lib/api";
import { placeCue } from "@/lib/answer";
import { panelParts, recordChips, TONE_CLASS, type Chip, type ImportanceView } from "@/lib/findContext";
import { SEQUENCING_URL } from "@/lib/publicView";

const pct = (v: number) => `${Math.round(v * 100)}%`;

function Chips({ chips, small }: { chips: Chip[]; small?: boolean }) {
  return (
    <span className="inline-flex flex-wrap gap-1.5 align-middle">
      {chips.map((c) => (
        <span key={c.level} data-testid={`chip-record-${c.level}`}
              className={`inline-flex items-center gap-1 rounded-full border ${small ? "px-2 py-0.5 text-xs" : "px-2.5 py-0.5 text-[13px]"} ${TONE_CLASS[c.tone]}`}>
          <Award className="h-3 w-3" aria-hidden />{c.text}
        </span>
      ))}
    </span>
  );
}

const LABEL_CLASS = "mb-1.5 text-xs font-semibold uppercase tracking-wider text-[#4f7a43]";

const PILL = {
  high: { cls: "bg-[#4f7a43] text-white", Icon: ArrowUp },
  medium: { cls: "bg-[#c9a227] text-white", Icon: Minus },
  low: { cls: "bg-[#e9e3dc] text-[#5c4a3a]", Icon: ArrowDown },
} as const;

function Recommendation({ v }: { v: ImportanceView }) {
  const pill = v.pill ? PILL[v.pill.level] : null;
  return (
    <div data-testid="panel-recommendation">
      <p className={LABEL_CLASS}>Collection recommendation</p>
      <div className="flex items-center gap-2">
        {pill && v.pill ? (
          <span className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-xs font-bold ${pill.cls}`}
                data-testid="pill-importance">
            <pill.Icon className="h-3 w-3" aria-hidden />{v.pill.label}
          </span>
        ) : (
          <Camera className="h-4 w-4 text-[#A87146]" aria-hidden />
        )}
        <span className="font-semibold text-[#4a3728]">{v.heading}</span>
      </div>
      {v.reasons.length > 0 && (
        <ul className="mt-1.5 space-y-1 text-sm text-[#5c4a3a]">
          {v.reasons.map((t) => <li key={t}>{t}</li>)}
        </ul>
      )}
      {v.sequencing && (
        <a href={SEQUENCING_URL} target="_blank" rel="noreferrer"
           className="mt-2 inline-flex items-center gap-1.5 text-sm font-semibold text-[#4f7a43] underline">
          <Dna className="h-3.5 w-3.5" aria-hidden />Send it for free DNA sequencing
        </a>
      )}
    </div>
  );
}

export function ContextPanel({ runId, r }: { runId: string; r: IdentifyResult }) {
  const q = useQuery({ queryKey: ["run-context", runId], queryFn: () => contextApi.read(runId),
                       staleTime: 10 * 60_000, retry: false });
  const species = r.ranks.species ?? [];
  const topName = species[0]?.name ?? null;
  const parts = panelParts(q.data, topName);
  if (!parts) return null;
  const { top, runnerUp } = parts;
  const cue = top ? placeCue(species[0]?.place) : [];
  const runnerConf = runnerUp ? species.find((c) => c.name === runnerUp.taxon)?.confidence : null;
  return <ContextPanelView parts={parts} cue={cue} runnerConf={runnerConf} />;
}

/** The panel from its parts alone. */
export function ContextPanelView({ parts, cue, runnerConf }: {
  parts: NonNullable<ReturnType<typeof panelParts>>; cue: string[]; runnerConf?: number | null;
}) {
  const { top, runnerUp, importance } = parts;
  // Side by side only when the card itself is wide enough (two models share a row otherwise).
  // Flex, not an auto-fit grid: the full-width runner-up line kept an empty third column open.
  return (
    <section className="flex flex-wrap gap-4 border-b border-[#4f7a43]/15 bg-white px-4 py-4 sm:px-6"
             data-testid="panel-find-context">
      {top && (
        <div className="min-w-0 flex-[1_1_260px]">
          <p className={LABEL_CLASS}>
            If DNA confirms <span className="sci normal-case">{top.taxon}</span>, your find would be the
          </p>
          <Chips chips={recordChips(top)} small />
          <p className="mt-1.5 text-xs text-muted-foreground">Among DNA-validated MycoMap records.</p>
          {cue.length > 0 && (
            <p className="mt-1 flex items-start gap-1 text-xs text-[#7a6a5a]" data-testid="text-context-nearest">
              <MapPin className="mt-px h-3.5 w-3.5 shrink-0" aria-hidden />{cue.join(" · ")}
            </p>
          )}
        </div>
      )}
      {importance && (
        <div className="min-w-0 flex-[1_1_260px] self-start rounded-md bg-[#faf9f7] px-3 py-2.5">
          <Recommendation v={importance} />
        </div>
      )}
      {runnerUp && (
        <p className={`basis-full text-[13px] text-[#5c4a3a] ${top || importance ? "border-t border-dashed border-[#eee5db] pt-2.5" : ""}`}
           data-testid="text-context-runner-up">
          Also in play: <span className="sci">{runnerUp.taxon}</span>
          {runnerConf != null && <> ({pct(runnerConf)})</>} would be{" "}
          <Chips chips={recordChips(runnerUp, true)} small />
        </p>
      )}
    </section>
  );
}
