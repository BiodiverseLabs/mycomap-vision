// The general answer for a find with no fungus in it, and the Ecology notes of a fungus find
// (lib/otherLife.ts). Blue-grey, not the fungus answer's green, so it isn't taken for MycoMap
// Vision's own answer.
import { Check, Info, Leaf, Lightbulb } from "lucide-react";
import type { OtherLife, PhotoResult } from "@/lib/api";
import {
  ecologyLine, kindLabel, LIFE_FOOTNOTE, LIFE_TITLE, lifeHint, lifeInatLine, lifeOthers, lifeSpecies,
  lifeSureAbove, recordsNote, type LifeInat,
} from "@/lib/otherLife";

export function OtherLifeBox({ life }: { life: OtherLife }) {
  const g = life.likely_genus;
  const species = lifeSpecies(life);
  const above = lifeSureAbove(life);
  const others = lifeOthers(life);
  const hint = lifeHint(life);
  return (
    <section className="border-b border-[#3f6b8a]/15 bg-[#eef3f7] px-4 py-5 sm:px-6 text-[#2f3a44]" data-testid="box-other-life">
      <p className="text-xs font-semibold uppercase tracking-wider text-[#3f6b8a]">{LIFE_TITLE}</p>
      {g ? (
        <div className="mt-1 flex flex-wrap items-center gap-x-3 gap-y-1">
          <span className="sci text-3xl font-semibold leading-tight text-[#1f2a33]" data-testid="text-life-genus">{g.name}</span>
          {g.common_name && <span className="text-lg text-[#4a5a66]">{g.common_name}</span>}
          {!g.sure && (
            <span className="rounded-full border border-[#3f6b8a]/40 px-2.5 py-0.5 text-xs font-medium text-[#3f6b8a]"
                  data-testid="text-life-not-certain">not certain</span>
          )}
        </div>
      ) : (
        <p className="mt-1 text-2xl font-semibold text-[#1f2a33]">No firm genus</p>
      )}
      <p className="mt-1 text-sm text-[#4a5a66]">
        {kindLabel(life)} · from the photos{life.region ? ` · ${life.region}` : ""}
        {above && <> · sure only of the {above.rank} <span className="sci">{above.text}</span></>}
      </p>
      {species && (
        <p className="mt-3 text-base text-[#1f2a33]" data-testid="text-life-species">
          <span className="font-semibold">Likely species: </span>
          <span className="sci font-medium">{species.name}</span>
          {species.common_name && <span className="text-[#5c4a3a]"> ({species.common_name})</span>}
        </p>
      )}
      {others.length > 0 && (
        <div className="mt-4 border-t border-[#3f6b8a]/15 pt-3">
          <p className="text-sm font-semibold text-[#2f3a44]">{species ? "Others it may be" : "Species it may be"}</p>
          <ul className="mt-2 space-y-1.5" data-testid="list-life-suggestions">
            {others.map((s) => {
              const few = recordsNote(s, life.region);
              return (
                <li key={s.name} className="flex flex-wrap items-baseline gap-x-2 text-sm">
                  <span className="sci font-medium text-[#1f2a33]">{s.name}</span>
                  {s.common_name && <span className="text-[#4a5a66]">{s.common_name}</span>}
                  {s.kind === "fungus" && (
                    <span className="rounded bg-[#f1f6ec] px-1.5 text-xs font-medium text-[#4f7a43]">a fungus</span>
                  )}
                  {few && <span className="text-xs text-muted-foreground">{few}</span>}
                </li>
              );
            })}
          </ul>
        </div>
      )}
      {hint && (
        <div className="mt-4 flex gap-2 rounded-md bg-white/70 p-3 text-sm text-[#2f3a44]" data-testid="text-life-hint">
          <Lightbulb className="mt-0.5 h-4 w-4 shrink-0 text-myco-tan" aria-hidden />{hint}
        </div>
      )}
      <p className="mt-4 flex gap-1.5 text-xs text-[#4a5a66]">
        <Info className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden /><span>{LIFE_FOOTNOTE}</span>
      </p>
    </section>
  );
}

const STRIP = "border-b border-[#A87146]/10 px-4 py-4 sm:px-6";

/** iNaturalist beside the general answer: one line when it agrees or isn't sure, a heading
 *  when it names something else. */
export function LifeInatSection({ i }: { i: LifeInat }) {
  const line = lifeInatLine(i);
  if (line) {
    return (
      <section className={STRIP} data-testid="section-inat-suggestions">
        <p className="flex items-baseline gap-1.5 text-sm text-[#5c4a3a]" data-testid="text-inat-quiet">
          {i.kind === "agrees" && <Check className="h-3.5 w-3.5 shrink-0 self-center text-[#4f7a43]" aria-hidden />}
          <span>{line.lead}{line.species && <> <span className="sci">{line.species}</span></>}{line.score}</span>
        </p>
      </section>
    );
  }
  if (i.kind !== "differs") return null;
  return (
    <section className={`${STRIP} space-y-2`} data-testid="section-inat-suggestions">
      <h3 className="text-sm font-semibold text-[#4a3728]">Second opinion from iNaturalist</h3>
      <p className="flex flex-wrap items-baseline gap-x-2 text-sm" data-testid="row-inat-life">
        <span className={`font-medium text-[#4a3728] ${i.rank === "species" || i.rank === "genus" ? "sci" : ""}`}>{i.name}</span>
        <span className="text-muted-foreground">{i.label}</span>
      </p>
    </section>
  );
}

/** The Ecology notes of a fungus find, under its answer: what its other photos show. */
export function EcologyNotes({ photos }: { photos: PhotoResult[] }) {
  if (!photos.length) return null;
  return (
    <div className="mt-4 rounded-md border border-[#3f6b8a]/20 bg-[#eef3f7] p-3 text-sm text-[#2f3a44]" data-testid="box-ecology">
      <p className="flex items-center gap-1.5 font-semibold">
        <Leaf className="h-4 w-4 shrink-0 text-[#4f7a43]" aria-hidden />Ecology note
      </p>
      <ul className="mt-1 space-y-0.5">
        {photos.map((p) => <li key={p.photo} data-testid={`text-ecology-${p.photo}`}>{ecologyLine(p)}</li>)}
      </ul>
      <p className="mt-1 text-xs text-[#4a5a66]">From BioCLIP 2.5's general names of life, not MycoMap Vision; about 1 in 10 is wrong.</p>
    </div>
  );
}
