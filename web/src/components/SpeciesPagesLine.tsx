// Under a species name in the answer: its habitat map in Atlas, its DNA finds in DataMine and
// its original description in Library, whichever exist. One small grey line, so that the answer
// stays the focus; nothing until mycomap.org has answered, and nothing when it can't.
import { useQuery } from "@tanstack/react-query";
import { elsewhereApi } from "@/lib/api";
import { speciesPageLinks } from "@/lib/speciesPages";

export function SpeciesPagesLine({ runId, n }: { runId?: string; n: { rank: string; name: string } }) {
  const q = useQuery({ queryKey: ["run-elsewhere", runId], queryFn: () => elsewhereApi.read(runId!),
                       enabled: !!runId && n.rank === "species", staleTime: 60 * 60_000, retry: false });
  return <SpeciesPagesView links={speciesPageLinks(q.data, n)} />;
}

/** The line from its links alone. */
export function SpeciesPagesView({ links }: { links: ReturnType<typeof speciesPageLinks> }) {
  if (!links.length) return null;
  return (
    <p className="mt-1.5 text-xs text-muted-foreground" data-testid="text-species-pages">
      {links.map(({ site, text, url }, i) => (
        <span key={site}>
          {i > 0 && " · "}
          <a href={url} className="underline decoration-dotted underline-offset-2 hover:text-myco-green">{text}</a>
        </span>
      ))}
    </p>
  );
}
