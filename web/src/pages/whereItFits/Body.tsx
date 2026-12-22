import {
  ArrowRight, Camera, ChartColumnIncreasing, Check, ListChecks, Map, Paintbrush, PiggyBank, RefreshCw,
  ScanEye, Sparkles, TrendingUp,
} from "lucide-react";
import { Bars, C, Cap, Card, FlowArrow, GHOST_BUTTON, H2, H3, Icon, Ink, Kicker, PRIMARY_BUTTON, Small, Sub, Tile, Wrap } from "@/components/Explainer";
import { PAGE_PHOTOS } from "@/lib/whereItFits";

// Where Vision fits (Steve, 2026-12-18), in the site's own design: the hero, section bands,
// headings, cards, tiles and bars of How it works and Get involved (components/Explainer.tsx).
// Every number is a fixed, dated figure from the 18 Dec checks; nothing is fetched.

/* Diagram colours: the site's ink, muted text and card border, and the chart green. */
const INK = "#4a3728";
const BODY = "#5c4a3a";
const MUTED = "#8a7a6a";
const EDGE = "#e2d5c7";
const CREAM = "#f8f5f0";
const ARROW = "#b9a48f";
const GREEN = C.s1;
const GDEEP = "#4f7a16";
const TEAL = "#3f8f8a";
const TAN = "#b08a5a";
const FONT = "'Source Sans 3', system-ui, sans-serif";
const DISPLAY = "'Libre Franklin', system-ui, sans-serif";

/** The overlay colours of the Features model's maps (render_features in the research repo). */
const FEATURE_COLOURS: Record<string, string> = {
  Cap: "#e05a4e", Gills: "#3f7de0", Stem: "#4cb85c", Ring: "#e8c43a", "Base / volva": "#9a6fd0",
  Pores: "#3fa3a0", "Other spore surface": "#2878b4", "Outer skin": "#c98a4b", "Spore mass": "#6b5a4a",
  "Pore at top": "#3fa3a0", "Sterile base": "#a0a0a0",
};

type Tone = "green" | "brown" | "plain";
const TONE: Record<Tone, string> = {
  green: "bg-myco-green/[.12] text-[#4f7a16]",
  brown: "bg-[#A36848]/[.12] text-[#7a4a2a]",
  plain: "bg-[#efe9e1] text-[#6f6257]",
};
const Pill = ({ tone, children }: { tone: Tone; children: React.ReactNode }) => (
  <span className={`inline-block whitespace-nowrap rounded-full px-2.5 py-0.5 text-xs font-semibold ${TONE[tone]}`}>{children}</span>
);
const Sci = ({ children }: { children: React.ReactNode }) => <span className="sci">{children}</span>;

/** A feature's colour chip, as on the coloring buttons. */
const Swatch = ({ name }: { name: string }) => (
  <span className="inline-flex items-center gap-1.5 rounded-full border border-[#A87146]/20 bg-white px-2.5 py-0.5 text-xs font-medium text-[#4a3728]">
    <span className="h-2.5 w-2.5 rounded-sm" style={{ background: FEATURE_COLOURS[name] }} aria-hidden />{name}
  </span>
);

/** The green-edged box the site uses for a line that matters (as PermissionBox). */
const EdgeBox = ({ children, className = "" }: { children: React.ReactNode; className?: string }) => (
  <div className={`rounded-lg border border-[#A87146]/20 border-l-4 bg-white px-4 py-3 text-[#4a3728] ${className}`}
       style={{ borderLeftColor: C.s1 }}>{children}</div>
);

/** A photo and its credit, as Research > Excluded photos shows one. */
function Photo({ file, urls, children }: { file: string; urls: Record<string, string>; children: React.ReactNode }) {
  const p = PAGE_PHOTOS[file];
  if (!urls[file] || !p) return null;
  return (
    <figure className="m-0 min-w-0">
      <div className="overflow-hidden rounded-md bg-[#111]">
        <img src={urls[file]} alt={p.alt} loading="lazy" decoding="async" className="block h-auto w-full" />
      </div>
      <figcaption className="mt-2 text-sm leading-snug text-[#5c4a3a]">{children}</figcaption>
      <p className="mt-0.5 text-[12px] text-[#6f6257]">
        <a href={`https://www.inaturalist.org/photos/${p.photoId}`} target="_blank" rel="noreferrer" className="underline">
          {p.licence === "CC0" ? p.credit : `© ${p.credit}`}, {p.licence}</a>
      </p>
    </figure>
  );
}

export function WhereItFits({ urls }: { urls: Record<string, string> }) {
  return (
    <div className="text-[#5c4a3a] leading-relaxed">
      <Hero />
      <CollectOrSkip />
      <BiggerGoal />
      <WhatVisionDoes />
      <FeaturesLoop />
      <WhatItSees urls={urls} />
      <FeaturesToVision urls={urls} />
      <VisionToFeatures />
      <Rounds />
      <HowWeWork />
      <Status />
      <Wrap className="!pt-0">
        <Small>Photos from iNaturalist, used under the licence shown with each; the colored
          overlays were added by MycoMap.</Small>
      </Wrap>
    </div>
  );
}

/* ------------------------------------------------------------------ hero */

const WINS = [
  { icon: <PiggyBank className="h-[18px] w-[18px]" />, title: "Fewer common barcodes", text: "Money goes to the most important finds." },
  { icon: <TrendingUp className="h-[18px] w-[18px]" />, title: "A steeper accumulation curve", text: "Increased rate of discovery." },
  { icon: <Sparkles className="h-[18px] w-[18px]" />, title: "Faster decisions", text: "New species reach the lab sooner." },
  { icon: <Map className="h-[18px] w-[18px]" />, title: "Quick range assessment", text: "To expand Atlas boundaries." },
];

function Hero() {
  return (
    <div className="bg-[#f8f5f0] border-b border-[#A87146]/10">
      <div className="mx-auto max-w-[1080px] px-4 sm:px-8 py-10">
        <span className="inline-flex items-center gap-1.5 rounded-full bg-myco-green/[.14] px-2.5 py-1 text-xs font-semibold uppercase tracking-[.06em] text-[#4f7a16]">
          <span className="h-2 w-2 shrink-0 rounded-full bg-[#7FAE34] shadow-[0_0_0_3px_hsl(82_53%_51%/.25)]" />
          Where Vision fits
        </span>
        <h1 className="font-display font-semibold text-[34px] sm:text-[44px] leading-[1.1] text-[#4a3728] mt-3.5">
          Vision isn't just about naming mushrooms
        </h1>
        <p className="text-[17px] sm:text-xl max-w-[720px] mt-3">
          It doesn't just answer “what is this?” It also answers “is this one worth collecting?”,
          for people in the field with the app.
        </p>
        <div className="mt-6 rounded-[10px] border border-[#A87146]/20 bg-white px-2 py-3 sm:px-6">
          <Flywheel />
        </div>
        <div className="mt-3 grid grid-cols-2 gap-3 lg:grid-cols-4" data-testid="hero-wins">
          {WINS.map((w) => (
            <div key={w.title} className="flex min-w-0 items-start gap-3 rounded-lg border border-[#A87146]/20 bg-white px-4 py-3.5">
              <Icon>{w.icon}</Icon>
              <span className="min-w-0 text-[13px] leading-snug"><b className="block text-[15px] font-semibold text-[#4a3728]">{w.title}</b>{w.text}</span>
            </div>
          ))}
        </div>
        <div className="flex flex-wrap gap-2.5 mt-6">
          <a href="/" className={PRIMARY_BUTTON}>Identify a fungus <ArrowRight className="h-4 w-4" aria-hidden /></a>
          <a href="/about" className={GHOST_BUTTON}>How it works</a>
        </div>
      </div>
    </div>
  );
}

function Flywheel() {
  const node = (x: number, y: number, w: number, h: number, title: string, sub: string, lead?: boolean) => (
    <g>
      <rect x={x - w / 2} y={y - h / 2} width={w} height={h} rx={h / 2} fill={lead ? GREEN : CREAM}
            stroke={lead ? GREEN : EDGE} strokeWidth="1.5" />
      <text x={x} y={y - 3} textAnchor="middle" fontFamily={DISPLAY} fontWeight="600" fontSize={lead ? 21 : 19}
            fill={lead ? "#ffffff" : INK}>{title}</text>
      <text x={x} y={y + 19} textAnchor="middle" fontSize="14" fill={lead ? "#ffffff" : BODY}>{sub}</text>
    </g>
  );
  return (
    <svg viewBox="0 30 800 390" role="img" className="mx-auto block h-auto w-full max-w-[760px]" fontFamily={FONT}
         aria-label="A loop: someone finds a fungus, Vision with Atlas and DNA records says whether to collect it, only those finds are barcoded, and what is learned improves the tree, Atlas and Vision.">
      <defs>
        <marker id="wif-fw" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
          <path d="M0,0 L10,5 L0,10 z" fill={ARROW} />
        </marker>
      </defs>
      <g fill="none" stroke={ARROW} strokeWidth="3" markerEnd="url(#wif-fw)">
        <path d="M515 90A230 150 0 0 1 608 157" /><path d="M608 283A230 150 0 0 1 515 350" />
        <path d="M285 350A230 150 0 0 1 192 283" /><path d="M192 157A230 150 0 0 1 285 90" />
      </g>
      <text x="400" y="208" textAnchor="middle" fontSize="19" fill={INK} fontFamily={DISPLAY} fontWeight="600">Every barcode goes</text>
      <text x="400" y="234" textAnchor="middle" fontSize="19" fill={INK} fontFamily={DISPLAY} fontWeight="600">where it teaches most</text>
      {node(400, 70, 200, 60, "Find", "photo in the field app")}
      {node(640, 220, 220, 80, "Collect?", "Vision + Atlas + DNA records", true)}
      {node(400, 370, 200, 60, "Barcode", "the finds that matter")}
      {node(160, 220, 220, 80, "Learn", "tree, Atlas and Vision improve")}
    </svg>
  );
}

/* ------------------------------------------------------------------ collect or skip */

const RULES: { when: string; detail?: string; collect: boolean }[] = [
  { when: "Vision isn't sure of the species", collect: true },
  { when: "Few DNA records", detail: "5 or fewer validated in the state, or 20 or fewer anywhere", collect: true },
  { when: "Outside its known range", detail: "more than 5 cells (0.1°) beyond every validated site on its Atlas map", collect: true },
  { when: "Known, well mapped, in range", collect: false },
];

function CollectOrSkip() {
  return (
    <Wrap testId="section-collect">
      <Kicker>Live in the field app</Kicker>
      <H2>Collect or skip: the app's call</H2>
      <Sub>When someone photographs a find, the app says whether it's worth collecting for DNA.</Sub>
      <div className="grid items-start gap-6 md:grid-cols-2">
        <div className="min-w-0 space-y-3">
          <Card className="!p-0">
            <ul className="divide-y divide-[#ece6de]">
              {RULES.map((r) => (
                <li key={r.when} className="flex items-start justify-between gap-3 px-5 py-3">
                  <span className="min-w-0 text-[15px]"><Ink>{r.when}</Ink>
                    {r.detail && <span className="block text-[13px] text-muted-foreground">{r.detail}</span>}</span>
                  <Pill tone={r.collect ? "green" : "plain"}>{r.collect ? "Collect" : "Skip"}</Pill>
                </li>
              ))}
            </ul>
          </Card>
          <Tile highlight value="84%" label="of collect-or-skip calls matched what DNA later showed"
                note="MycoMap Vision v2 on 50 records validated by DNA afterwards, 29 Nov 2026; the older v1 scored 82%." />
        </div>
        <Card>
          <AccumulationCurve />
          <Cap className="!mt-1">The aim. An illustration, not data.</Cap>
        </Card>
      </div>
    </Wrap>
  );
}

function AccumulationCurve() {
  return (
    <svg viewBox="0 0 440 280" role="img" className="block h-auto w-full" fontFamily={FONT}
         aria-label="Illustration: species found against collections made. Barcoding the finds Vision recommends climbs faster than barcoding every find.">
      <path d="M50 20V240H420" fill="none" stroke={MUTED} strokeWidth="2" />
      <path d="M50 240C120 150 200 110 410 80" fill="none" stroke={ARROW} strokeWidth="3.5" strokeDasharray="8 6" />
      <path d="M50 240C100 110 180 55 410 30" fill="none" stroke={GREEN} strokeWidth="4.5" />
      <g fontSize="15">
        <text x="408" y="52" textAnchor="end" fontWeight="600" fill={GDEEP}>barcode what Vision recommends</text>
        <text x="408" y="104" textAnchor="end" fill={MUTED}>barcode every find</text>
        <text x="235" y="266" textAnchor="middle" fill={BODY}>collections made</text>
        <text x="36" y="130" textAnchor="middle" transform="rotate(-90 36 130)" fill={BODY}>species found</text>
      </g>
    </svg>
  );
}

/* ------------------------------------------------------------------ bigger goal */

const LAYERS = [
  { name: "DNA", text: "The ITS tree: one layer, not the whole", colour: INK },
  { name: "Vision", text: "Best proxy for morphology", colour: GDEEP },
  { name: "Found nearby", text: "Collected close together", colour: TEAL },
  { name: "Same host tree", text: "Ecology: the same host or substrate", colour: "#8a6a3e" },
  { name: "Other 'omics", text: "Later", colour: MUTED },
  { name: "Replication", text: "Exact sequence variants, dereplicated; weight added after the tree", colour: INK },
];

function BiggerGoal() {
  return (
    <Wrap band testId="section-goal">
      <Kicker>The bigger goal</Kicker>
      <H2>A taxonomy that keeps learning</H2>
      <EdgeBox className="mb-2 max-w-[760px] font-display text-lg sm:text-xl leading-snug">
        A continually updated fungal taxonomy that starts from DNA, is informed by vision and
        geography, and is open to expert curation.
      </EdgeBox>
      <Small className="mb-7">From the December 2026 taxonomy update.</Small>
      <div className="grid items-start gap-6 md:grid-cols-[minmax(0,3fr)_minmax(0,2fr)]">
        <Card>
          <EvidenceNetwork />
          <Cap>Dots are collections. A thicker line is replicated evidence. A schematic, not data.</Cap>
        </Card>
        <Card>
          <div className="mb-2 flex items-center justify-between gap-2"><H3 className="!mb-0">Lines of evidence</H3><Pill tone="plain">Early thinking</Pill></div>
          <ul className="divide-y divide-[#ece6de]">
            {LAYERS.map((l) => (
              <li key={l.name} className="py-2.5 text-sm leading-snug">
                <b className="block text-[15px] font-semibold" style={{ color: l.colour }}>{l.name}</b>{l.text}
              </li>
            ))}
          </ul>
        </Card>
      </div>
    </Wrap>
  );
}

function EvidenceNetwork() {
  const dots: [number, number][] = [[120, 90], [260, 60], [200, 210], [390, 160], [340, 300], [540, 90], [570, 250], [720, 160], [760, 310]];
  return (
    <svg viewBox="60 14 830 326" role="img" className="block h-auto w-full" fontFamily={FONT}
         aria-label="Schematic network: collections as dots, joined by lines of different kinds: DNA, look-alike from Vision, found nearby, same host tree, and a dashed future omics layer. A thick DNA line marks replicated evidence.">
      <g fill="none" strokeLinecap="round">
        <path d="M120 90L260 60" stroke={INK} strokeWidth="9" />
        <path d="M260 60L390 160M390 160L540 90M540 90L720 160M200 210L340 300M570 250L760 310" stroke={INK} strokeWidth="3" />
        <path d="M120 90L200 210M200 210L390 160M570 250L720 160M340 300L570 250" stroke={GREEN} strokeWidth="3.5" />
        <path d="M390 160L570 250M720 160L760 310" stroke={TEAL} strokeWidth="3" />
        <path d="M540 90L570 250" stroke={TAN} strokeWidth="3" />
        <path d="M200 210L570 250" stroke={ARROW} strokeWidth="2.5" strokeDasharray="3 7" />
      </g>
      <g fill="#ffffff" stroke={INK} strokeWidth="3">
        {dots.map(([x, y]) => <circle key={`${x}-${y}`} cx={x} cy={y} r="13" />)}
      </g>
      <g fontSize="17" fill={BODY}>
        <text x="96" y="40" fontWeight="600" fill={INK}>DNA, replicated</text>
        <text x="450" y="108" textAnchor="middle">DNA</text>
        <text x="122" y="160" fontWeight="600" fill={GDEEP}>Vision: look alike</text>
        <text x="470" y="194" fill={TEAL} fontWeight="600">found nearby</text>
        <text x="560" y="172" fill="#8a6a3e" fontWeight="600">same host tree</text>
        <text x="330" y="246" fill={MUTED}>other 'omics, later</text>
        <text x="760" y="245" fill={TEAL}>found nearby</text>
        <text x="430" y="300" fill={GDEEP}>look alike</text>
      </g>
    </svg>
  );
}

/* ------------------------------------------------------------------ what Vision does */

const JOBS: { tone: Tone; status: string; title: string; text: string }[] = [
  { tone: "green", status: "Live", title: "Recommend", text: "Collect or skip, in the field app." },
  { tone: "green", status: "Live", title: "Identify", text: "The species guess feeds the call." },
  { tone: "brown", status: "Next", title: "Score look-alikes", text: "How alike any two observations look." },
  { tone: "brown", status: "Next", title: "Find the field cut", text: "Where photos stop telling groups apart; informs ranks." },
  { tone: "plain", status: "Research", title: "Explain differences", text: "Which feature makes two groups differ." },
];

function WhatVisionDoes() {
  return (
    <Wrap testId="section-jobs">
      <Kicker>Everything Vision connects to</Kicker>
      <H2>What Vision does</H2>
      <Sub>Naming the species is one job of five. Solid lines run today; dashed ones are next, being built or planned.</Sub>
      <Card className="mb-4 overflow-x-auto">
        <Hub />
        <div className="mt-2 flex flex-wrap items-center gap-x-5 gap-y-1 text-[13px] text-muted-foreground">
          <span className="inline-flex items-center gap-2"><span className="inline-block w-7 border-t-[3px]" style={{ borderColor: GDEEP }} />Running</span>
          <span className="inline-flex items-center gap-2"><span className="inline-block w-7 border-t-2 border-dashed" style={{ borderColor: MUTED }} />Next, building or planned</span>
          <span>As of 18 Dec 2026.</span>
        </div>
      </Card>
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
        {JOBS.map((j) => (
          <Card key={j.title} className="!p-4">
            <Pill tone={j.tone}>{j.status}</Pill>
            <H3 className="mt-2.5">{j.title}</H3>
            <p className="text-sm leading-snug">{j.text}</p>
          </Card>
        ))}
      </div>
    </Wrap>
  );
}

const HUB_NODES: { id: string; title: string; sub: string; x: number; y: number }[] = [
  { id: "rg", title: "“Research Grade”", sub: "which outside photos to trust", x: 450, y: 52 },
  { id: "app", title: "Field app", sub: "people collecting", x: 150, y: 120 },
  { id: "zen", title: "Open release", sub: "Zenodo, citable", x: 110, y: 250 },
  { id: "val", title: "Validation", sub: "DNA checks each name", x: 150, y: 380 },
  { id: "feat", title: "Features model", sub: "cap, gills, stem…", x: 450, y: 432 },
  { id: "tree", title: "DNA tree", sub: "the taxonomy", x: 750, y: 380 },
  { id: "atl", title: "Atlas", sub: "range maps", x: 750, y: 120 },
];
/** [node, which way, label, running?, label offset]: "out" points from Vision to the node. */
const HUB_EDGES: [string, "in" | "out" | "both", string, boolean, number, [number, number, "start" | "middle" | "end"]?][] = [
  ["rg", "in", "vetted outside photos", false, 0],
  ["app", "out", "collect or skip", true, 0],
  ["zen", "out", "model + dataset", false, 0, [6, -12, "middle"]],
  ["val", "out", "does the photo agree?", true, -9, [-14, -6, "end"]],
  ["val", "in", "DNA-checked labels", true, 9, [22, 14, "start"]],
  ["feat", "both", "the Features loop", false, 0, [12, 0, "start"]],
  ["tree", "out", "look-alike scores", false, 0],
  ["atl", "in", "where it can live", true, 0],
];

function Hub() {
  const cx = 450, cy = 240, W = 200, H = 58;
  return (
    <svg viewBox="0 0 900 480" role="img" className="block h-auto w-full min-w-[560px]" fontFamily={FONT}
         aria-label="Everything Vision connects to: it sends collect-or-skip calls to the field app, gets DNA-checked labels from Validation and tells it whether the photo agrees, learns where a species can live from Atlas; next, vetted outside photos from “Research Grade”, look-alike scores for the DNA tree, the Features loop and an open release on Zenodo.">
      <defs>
        {(["live", "next"] as const).map((k) => (
          <marker key={k} id={`wif-hub-${k}`} viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="8" markerHeight="8" orient="auto-start-reverse">
            <path d="M0,1 L10,5 L0,9 z" fill={k === "live" ? GDEEP : MUTED} />
          </marker>
        ))}
      </defs>
      {HUB_EDGES.map(([id, way, label, live, off, place]) => {
        const n = HUB_NODES.find((h) => h.id === id)!;
        const dx = n.x - cx, dy = n.y - cy, L = Math.hypot(dx, dy), ux = dx / L, uy = dy / L;
        const px = -uy * off, py = ux * off;
        const a = [cx + ux * 96 + px, cy + uy * 44 + py];
        const t = Math.min(dx ? (W / 2 + 6) / Math.abs(dx) : 1e9, dy ? (H / 2 + 6) / Math.abs(dy) : 1e9);
        const b = [n.x - dx * t + px, n.y - dy * t + py];
        const [x1, y1, x2, y2] = way === "in" ? [b[0], b[1], a[0], a[1]] : [a[0], a[1], b[0], b[1]];
        const colour = live ? GDEEP : MUTED, marker = `url(#wif-hub-${live ? "live" : "next"})`;
        const mx = (a[0] + b[0]) / 2 + (place?.[0] ?? 0), my = (a[1] + b[1]) / 2 + (place?.[1] ?? 0);
        return (
          <g key={`${id}-${way}`}>
            <line x1={x1} y1={y1} x2={x2} y2={y2} stroke={colour} strokeWidth={live ? 2.6 : 2}
                  strokeDasharray={live ? undefined : "6 5"} markerEnd={marker}
                  markerStart={way === "both" ? marker : undefined} />
            <text x={mx} y={my} textAnchor={place?.[2] ?? "middle"} fontSize="14.5" fontWeight="600" fill={colour}
                  paintOrder="stroke" stroke="#ffffff" strokeWidth="5">{label}</text>
          </g>
        );
      })}
      {HUB_NODES.map((n) => (
        <g key={n.id}>
          <rect x={n.x - W / 2} y={n.y - H / 2} width={W} height={H} rx="10" fill="#ffffff" stroke={EDGE} strokeWidth="1.5" />
          <text x={n.x} y={n.y - 4} textAnchor="middle" fontSize="17" fontWeight="600" fill={INK} fontFamily={DISPLAY}>{n.title}</text>
          <text x={n.x} y={n.y + 16} textAnchor="middle" fontSize="13.5" fill={MUTED}>{n.sub}</text>
        </g>
      ))}
      <ellipse cx={cx} cy={cy} rx="92" ry="42" fill={GREEN} />
      <text x={cx} y={cy - 2} textAnchor="middle" fontSize="22" fontWeight="600" fill="#ffffff" fontFamily={DISPLAY}>Vision</text>
      <text x={cx} y={cy + 18} textAnchor="middle" fontSize="13" fill="#ffffff">fine-tuned on DNA records</text>
    </svg>
  );
}

/* ------------------------------------------------------------------ the Features loop */

const TOOLS = [
  { name: "Vision", text: "Fine-tuned on DNA-verified records, plus the nearest specimens. Base: BioCLIP 2.5 Huge (base model, not fine-tuned)." },
  { name: "Features model", text: "Names the cap, gills, stem … in each square of a 32 × 32 grid." },
  { name: "SAM", text: "Draws edges only; knows nothing about fungi." },
  { name: "SAE", text: "Splits a photo into 16,384 patterns; 111 fungus-specific so far." },
];

function FeaturesLoop() {
  return (
    <Wrap band testId="section-loop">
      <Kicker>How Vision gets sharper</Kicker>
      <H2>The Features loop</H2>
      <Sub>Vision and our Features model (cap, gills, stem, ring …) teach each other. Most arrows are planned, not built yet.</Sub>
      <Card className="overflow-x-auto">
        <LoopDiagram />
      </Card>
      <div className="mt-3 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        {TOOLS.map((t) => (
          <Card key={t.name} className="!p-4"><H3>{t.name}</H3><p className="text-sm leading-snug">{t.text}</p></Card>
        ))}
      </div>
    </Wrap>
  );
}

function LoopDiagram() {
  const pill = (x: number, y: number, h: number, title: string, sub: string, stroke: string) => (
    <g>
      <rect x={x - 95} y={y} width="190" height={h} rx={h / 2} fill="#ffffff" stroke={stroke} strokeWidth="1.5" />
      <text x={x} y={y + 20} textAnchor="middle" fontSize="14" fontWeight="600" fill={INK}>{title}</text>
      <text x={x} y={y + 38} textAnchor="middle" fontSize="12.5" fill={MUTED}>{sub}</text>
    </g>
  );
  return (
    <svg viewBox="0 0 800 480" role="img" className="mx-auto block h-auto w-full min-w-[560px] max-w-[860px]" fontFamily={FONT}
         aria-label="A loop between MycoMap Vision and the Features model. Feature maps flow to Vision; Vision's confused species and the record's genus flow back. Contributors color photos for the Features model; SAM only draws edges; Vision can ask observers for a missing view.">
      <defs>
        <marker id="wif-lp" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill={ARROW} /></marker>
        <marker id="wif-lg" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill={GREEN} /></marker>
      </defs>
      <path d="M556 146 C480 40, 320 40, 244 146" fill="none" stroke={ARROW} strokeWidth="3" markerEnd="url(#wif-lp)" />
      <path d="M244 314 C320 420, 480 420, 556 314" fill="none" stroke={ARROW} strokeWidth="3" markerEnd="url(#wif-lp)" />
      <text x="400" y="30" textAnchor="middle" fontFamily={DISPLAY} fontWeight="600" fontSize="17" fill={INK}>Features → Vision</text>
      <g textAnchor="middle" fontSize="15" fill={BODY}>
        <text x="400" y="106">which feature it reads</text>
        <text x="400" y="128">ask for the missing view</text>
        <text x="400" y="150">look-alikes, feature by feature</text>
        <text x="400" y="172">feature crops as extra views</text>
        <text x="400" y="272">confused pairs pick photos</text>
        <text x="400" y="294">genus picks the buttons</text>
      </g>
      <text x="400" y="440" textAnchor="middle" fontFamily={DISPLAY} fontWeight="600" fontSize="17" fill={INK}>Vision → Features</text>
      <circle cx="170" cy="230" r="108" fill={CREAM} stroke={EDGE} strokeWidth="2" />
      <g textAnchor="middle" fill={INK}>
        <text x="170" y="204" fontFamily={DISPLAY} fontWeight="600" fontSize="20">MycoMap Vision</text>
        <text x="170" y="230" fontSize="15">names the species</text>
        <text x="170" y="256" fontSize="13" fill={BODY}>fine-tuned on DNA records</text>
        <text x="170" y="275" fontSize="13" fill={BODY}>+ nearest specimens</text>
      </g>
      <circle cx="630" cy="230" r="108" fill={GREEN} />
      <g textAnchor="middle" fill="#ffffff">
        <text x="630" y="204" fontFamily={DISPLAY} fontWeight="600" fontSize="20">Features model</text>
        <text x="630" y="230" fontSize="15">labels every square</text>
        <text x="630" y="256" fontSize="13">32 × 32 grid on DINOv3</text>
        <text x="630" y="275" fontSize="13">cap, gills, stem, ring …</text>
      </g>
      <line x1="120" y1="68" x2="128" y2="132" stroke={EDGE} strokeWidth="2" strokeDasharray="5 5" />
      {pill(105, 22, 46, "Reference specimens", "matched by nearest photo", EDGE)}
      <line x1="684" y1="68" x2="676" y2="132" stroke={EDGE} strokeWidth="2" strokeDasharray="5 5" />
      {pill(695, 22, 46, "SAM draws the edges", "knows nothing about fungi", EDGE)}
      <line x1="128" y1="330" x2="112" y2="394" stroke={ARROW} strokeWidth="2" markerEnd="url(#wif-lp)" />
      {pill(105, 400, 56, "Observers", "asked for the underside", EDGE)}
      <line x1="690" y1="398" x2="674" y2="338" stroke={GREEN} strokeWidth="2.5" markerEnd="url(#wif-lg)" />
      {pill(695, 400, 56, "Contributors color", "check photos weigh each person", GREEN)}
    </svg>
  );
}

/* ------------------------------------------------------------------ what it sees */

const SEES: { file: string; name: string; text: string }[] = [
  { file: "feat-laccaria.jpg", name: "Laccaria amethystina", text: "caps, gills, stems" },
  { file: "feat-amanita.jpg", name: "Amanita amerivirosa", text: "cap, stem, a little base" },
  { file: "feat-daedaleopsis.jpg", name: "Daedaleopsis confragosa", text: "the pore surface" },
  { file: "feat-boletus.jpg", name: "Boletus edulis", text: "a miss: the stem read as pores" },
  { file: "feat-lycoperdon.jpg", name: "Lycoperdon perlatum", text: "no puffballs colored yet, so it borrows other words" },
];

function WhatItSees({ urls }: { urls: Record<string, string> }) {
  return (
    <Wrap testId="section-sees">
      <Kicker>Real output · 18 Dec model</Kicker>
      <H2>What our Features model sees today</H2>
      <Sub>Training photos nobody colored, and the model never saw. Squares it is under 50% sure of are left clear.</Sub>
      <div className="mb-5 flex flex-wrap gap-2">
        {["Cap", "Gills", "Stem", "Base / volva", "Pores", "Other spore surface"].map((n) => <Swatch key={n} name={n} />)}
      </div>
      <div className="grid gap-x-4 gap-y-6 sm:grid-cols-2 lg:grid-cols-3">
        {SEES.map((s) => (
          <Photo key={s.file} file={s.file} urls={urls}><Sci>{s.name}</Sci>: {s.text}</Photo>
        ))}
      </div>
    </Wrap>
  );
}

/* ------------------------------------------------------------------ Features -> Vision */

const LOOKS: { file: string; name: string; text: string }[] = [
  { file: "att-222661230.jpg", name: "Pluteus deceptivus", text: "reads the gills" },
  { file: "att-23872818.jpg", name: "Entoloma setastipes", text: "ignores the slip" },
  { file: "att-554818809.jpg", name: "Pluteus longistriatus", text: "ignores the bag" },
];
const SHARE: [string, number, number][] = [["Cap", 14, 21], ["Spore surface", 12, 17], ["Stem", 3, 5], ["Background", 70, 56]];
const BLUR: [string, number, number][] = [["Cap", 54, 11], ["Spore surface", 40, 11], ["Stem", 28, 6]];
const NEXT: { title: string; status: string; tone: Tone; text: React.ReactNode }[] = [
  { title: "Ask for the missing view", status: "Planned", tone: "brown", text: "“Add the underside”, and for Amanita, “the base”." },
  { title: "Look-alikes, feature by feature", status: "Planned", tone: "brown", text: <><Sci>Amanita amerivirosa</Sci> vs <Sci>Leucoagaricus leucothites</Sci></> },
  { title: "Feature crops as extra views", status: "Decided 31 Oct", tone: "green", text: "Beside the originals, never instead. Past test: +2.9 points, not significant." },
  { title: "Background stays", status: "Decided", tone: "green", text: "Habitat helps; greying out slips hurt." },
];

/** Two bars per row, in the Bars component's style: grey first, then green. */
function PairBars({ rows, first, second, testId }: {
  rows: [string, number, number][]; first: (r: [string, number, number]) => [number, string];
  second: (r: [string, number, number]) => [number, string]; testId: string;
}) {
  return (
    <div className="flex flex-col gap-3" data-testid={testId}>
      {rows.map((r) => {
        const [a, at] = first(r), [b, bt] = second(r);
        return (
          <div key={r[0]} className="grid items-center gap-3 text-sm" style={{ gridTemplateColumns: "104px minmax(0,1fr)" }}>
            <span className="leading-tight">{r[0]}</span>
            <span className="flex flex-col gap-1 mr-[6.5rem]">
              {([[a, at, C.rest], [b, bt, C.s1]] as const).map(([v, text, colour], i) => (
                <span key={i} className="relative h-3.5">
                  <span className="absolute left-0 top-0 h-3.5 rounded-r min-w-[2px]" style={{ width: `${v}%`, background: colour }} />
                  <span className="absolute top-0 whitespace-nowrap pl-2 text-[12px] font-semibold leading-[14px] text-[#4a3728] tabular-nums" style={{ left: `${v}%` }}>{text}</span>
                </span>
              ))}
            </span>
          </div>
        );
      })}
    </div>
  );
}

function FeaturesToVision({ urls }: { urls: Record<string, string> }) {
  return (
    <Wrap band testId="section-features-to-vision">
      <Kicker>Features → Vision</Kicker>
      <H2>Which feature Vision reads</H2>
      <Sub>Where Vision looks: the bright parts of each map are where its evidence came from.</Sub>
      <div className="grid gap-x-4 gap-y-6 sm:grid-cols-3">
        {LOOKS.map((l) => (
          <Photo key={l.file} file={l.file} urls={urls}><Sci>{l.name}</Sci>: {l.text}</Photo>
        ))}
      </div>
      <Cap className="max-w-[760px]">Vision v1 maps on training photos, October; the red outline is the specimen and each
        answer was right. Across the October checks Vision focused on the specimen 85% of the time, and blurring
        the fungus lost 88–91% of right answers.</Cap>

      <div className="mt-8 grid gap-4 md:grid-cols-2">
        <Card>
          <div className="mb-3 flex items-center justify-between gap-2"><H3 className="!mb-0">Attention against size</H3><Pill tone="green">Checked 18 Dec</Pill></div>
          <Small className="mb-3">Share of the photo (grey), then share of Vision's attention (green).</Small>
          <PairBars testId="bars-share" rows={SHARE} first={(r) => [r[1], `${r[1]}%`]} second={(r) => [r[2], `${r[2]}%`]} />
        </Card>
        <Card>
          <div className="mb-3 flex items-center justify-between gap-2"><H3 className="!mb-0">Blur it and answers go</H3><Pill tone="green">Checked 18 Dec</Pill></div>
          <Small className="mb-3">Right answers lost when the same area is blurred at random (grey), then when the feature is (green).</Small>
          <PairBars testId="bars-blur" rows={BLUR} first={(r) => [r[2], `${r[2]}% random`]} second={(r) => [r[1], `${r[1]}%`]} />
        </Card>
      </div>
      <ul className="mt-4 grid gap-3 md:grid-cols-3">
        <li><Card className="h-full !p-4 text-sm leading-snug"><Ink>Hottest spot.</Ink> Cap in 41% of photos, spore surface 32%, stem 10%, background 16%.</Card></li>
        <li><Card className="h-full !p-4 text-sm leading-snug"><Ink>Wrong answers aren't from reading the wrong feature.</Ink> Right answers came from photos showing more cap (15% of the view against 11%). Most misses are near relatives, such as <Sci>Boletus billieae</Sci> for <Sci>Baorangia bicolor</Sci>.</Card></li>
        <li><Card className="h-full !p-4 text-sm leading-snug"><Ink>Rings and volvas are too small to measure yet.</Ink> A ring showed on 2 photos; bases cover about 2% of the view, smaller than one of the patches Vision sees.</Card></li>
      </ul>
      <Small className="mt-3 max-w-[760px]">A check on 1,320 Vision training photos, each scored with its own record left out
        (180 colored by hand, 1,140 by the Features model). Vision v1 named 69% right. A check, not a published result.</Small>

      <div className="mt-8 grid items-start gap-4 md:grid-cols-2">
        <EdgeBox className="!py-4">
          <H3>So the lever is the photo</H3>
          <p className="text-[15px] text-[#5c4a3a]">Ask for the underside and the base, and add feature crops (the stem base for
            Amanita), rather than teaching Vision where to look. Ring and base coloring rounds come first.</p>
        </EdgeBox>
        <Card className="!p-0">
          <ul className="divide-y divide-[#ece6de]">
            {NEXT.map((n) => (
              <li key={n.title} className="px-5 py-3 text-sm leading-snug">
                <span className="flex flex-wrap items-center gap-2"><Ink>{n.title}</Ink><Pill tone={n.tone}>{n.status}</Pill></span>
                <span className="mt-0.5 block text-muted-foreground">{n.text}</span>
              </li>
            ))}
          </ul>
        </Card>
      </div>
    </Wrap>
  );
}

/* ------------------------------------------------------------------ Vision -> Features */

function VisionToFeatures() {
  return (
    <Wrap testId="section-vision-to-features">
      <Kicker>Vision → Features</Kicker>
      <H2>Vision tells the Features model what to learn next</H2>
      <div className="mt-6 grid gap-4 md:grid-cols-3">
        <Card>
          <Pill tone="brown">Planned</Pill>
          <H3 className="mt-2.5">Confusions pick the photos</H3>
          <div className="my-3 flex flex-wrap items-center gap-2 text-sm">
            <span className="rounded-md bg-[#f4f1ec] px-2.5 py-1"><Sci>Amanita amerivirosa</Sci></span>
            <span aria-label="mixed up with" className="font-semibold text-[#4f7a16]">⇄</span>
            <span className="rounded-md bg-[#f4f1ec] px-2.5 py-1"><Sci>Leucoagaricus leucothites</Sci></span>
          </div>
          <p className="text-sm leading-snug">Pairs Vision mixes up go to the front of the coloring queue.</p>
        </Card>
        <Card>
          <Pill tone="green">Live for staff</Pill>
          <H3 className="mt-2.5">The genus picks the buttons</H3>
          <Small className="mt-2 mb-1.5">Gilled mushroom</Small>
          <div className="flex flex-wrap gap-1.5">{["Cap", "Gills", "Stem", "Ring", "Base / volva"].map((n) => <Swatch key={n} name={n} />)}</div>
          <Small className="mt-3 mb-1.5">Puffball</Small>
          <div className="flex flex-wrap gap-1.5">{["Outer skin", "Spore mass", "Pore at top", "Sterile base"].map((n) => <Swatch key={n} name={n} />)}</div>
        </Card>
        <Card>
          <Pill tone="plain">Untested</Pill>
          <H3 className="mt-2.5">One shared model, later</H3>
          <div className="my-3 flex flex-wrap items-center gap-2 text-sm font-semibold text-[#4a3728]">
            <span className="rounded-full border border-[#A87146]/25 px-3 py-0.5">Vision</span>+
            <span className="rounded-full border border-[#A87146]/25 px-3 py-0.5">Features</span>=
            <span className="rounded-full bg-myco-green px-3 py-0.5 text-white">one model</span>
          </div>
          <p className="text-sm leading-snug">If the Features model works on Vision's own embeddings.</p>
        </Card>
      </div>
    </Wrap>
  );
}

/* ------------------------------------------------------------------ rounds */

const ROUND_STEPS = [
  { icon: <Paintbrush className="h-[18px] w-[18px]" />, title: "People color the features", text: "on a coloring page, staff only for now" },
  { icon: <ListChecks className="h-[18px] w-[18px]" />, title: "Check photos", text: "known answers score each person" },
  { icon: <Camera className="h-[18px] w-[18px]" />, title: "A round fills", text: "for example, 1,000 photos" },
  { icon: <RefreshCw className="h-[18px] w-[18px]" />, title: "The Features model learns", text: "retrained on the new colors" },
  { icon: <ChartColumnIncreasing className="h-[18px] w-[18px]" />, title: "Before and after", text: "stem 69% → 77% (18 Dec)" },
  { icon: <ScanEye className="h-[18px] w-[18px]" />, title: "Better maps to Vision", text: "its confusions pick the next round" },
];

function Rounds() {
  return (
    <Wrap band testId="section-rounds">
      <Kicker>How the Features model improves</Kicker>
      <H2>Rounds of coloring</H2>
      <Sub>In the first phase, a small paid team may do the coloring.</Sub>
      <div className="grid gap-y-1 md:grid-cols-[repeat(5,minmax(0,1fr)_auto)_minmax(0,1fr)] md:gap-x-1.5">
        {ROUND_STEPS.flatMap((s, i) => [
          <Card key={s.title} className="!p-4">
            <Icon brown={i === ROUND_STEPS.length - 1}>{s.icon}</Icon>
            <H3 className="mt-2.5 !text-base">{s.title}</H3>
            <p className="text-[13px] leading-snug">{s.text}</p>
          </Card>,
          ...(i < ROUND_STEPS.length - 1 ? [<FlowArrow key={`a${i}`} small />] : []),
        ])}
      </div>
    </Wrap>
  );
}

/* ------------------------------------------------------------------ how we work */

const PRINCIPLES: [string, string][] = [
  ["Barcode where it teaches most.", "Vision picks; DNA decides."],
  ["Start from DNA.", "Names are set aside while the tree builds."],
  ["Let the methods decide,", "not a call on every sequence."],
  ["Build the structure once.", "The species level depends on the purpose."],
  ["Work where IDs fail.", ""],
  ["Add, never replace.", ""],
  ["Real output, real numbers.", "Held-out photos stay sealed."],
  ["Check independently.", "DINOv3 never learned our names."],
  ["Research reads, never writes.", ""],
];

function HowWeWork() {
  return (
    <Wrap testId="section-principles">
      <Kicker>Principles</Kicker>
      <H2>How we work</H2>
      <ul className="mt-6 grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
        {PRINCIPLES.map(([lead, rest]) => (
          <li key={lead} className="flex items-start gap-3 text-[15px] leading-snug">
            <Icon><Check className="h-[18px] w-[18px]" aria-hidden /></Icon>
            <span className="pt-1.5"><Ink>{lead}</Ink>{rest && ` ${rest}`}</span>
          </li>
        ))}
      </ul>
    </Wrap>
  );
}

/* ------------------------------------------------------------------ status */

const FEATURE_SCORES: [string, number, string][] = [
  ["Cap", 89, "89%"], ["Gills", 85, "85%"], ["Stem", 77, "77% (was 69%)"], ["Ring", 0, "0%"], ["Base / volva", 0, "0%"],
];
const MARKED: [string, number][] = [
  ["Gilled", 60], ["Boletes, polypores", 60], ["Crusts, teeth, corals", 60], ["Cups", 0], ["Puffballs", 0], ["Jelly fungi", 0],
];
const TREE: [string, number][] = [
  ["DNA sequences collected", 343836], ["Usable full barcodes", 220211], ["Groups in the tree", 110872],
];

function Status() {
  return (
    <Wrap band id="status" testId="section-status">
      <Kicker>Where it stands · 21 Dec 2026</Kicker>
      <H2>Status</H2>
      <Sub>Collection recommendations are live in the app. The coloring page is on the Vision site for staff; what the Features model learns does not feed Vision yet.</Sub>
      <div className="grid gap-4 md:grid-cols-2">
        <Card>
          <H3>How often the Features model gets each feature right</H3>
          <Small className="mb-3">After the 18 Dec retrain.</Small>
          <Bars labelWidth={96} testId="bars-features" rows={FEATURE_SCORES.map(([label, v, text]) => ({
            label, frac: v / 100, text, color: C.s1, title: `${label}: ${text}` }))} />
          <Cap>Only 40 ring and 91 base squares are marked so far, so ring and base rounds come first.</Cap>
        </Card>
        <Card>
          <H3>Photos marked: 180</H3>
          <Small className="mb-3">By group of fungi, as of 18 Dec.</Small>
          <Bars labelWidth={150} testId="bars-marked" rows={MARKED.map(([label, v]) => ({
            label, frac: v / 60, text: String(v), color: C.s1, title: `${label}: ${v} photos` }))} />
        </Card>
        <Card>
          <div className="mb-1 flex flex-wrap items-center gap-2"><H3 className="!mb-0">Do species that look alike share DNA?</H3><Pill tone="green">First results</Pill></div>
          <p className="mt-2 text-sm leading-snug"><Ink>Yes, to a degree.</Ink> We compared photos and DNA barcodes for
            322 <Sci>Russula</Sci> and 211 <Sci>Amanita</Sci> species, using image models never trained on our names. For
            23–37% of species, the one that looks most alike is also one of its three nearest in DNA. Chance would give about 1%.</p>
          <Cap>The link is moderate (correlation 0.31–0.39), and weak among the closest <Sci>Amanita</Sci> relatives.
            A check on 15,726 collections, not a published result.</Cap>
        </Card>
        <Card>
          <H3>How big is the DNA tree?</H3>
          <div className="mt-3">
            <Bars labelWidth={150} testId="bars-tree" rows={TREE.map(([label, v]) => ({
              label, frac: v / TREE[0][1], text: v.toLocaleString("en-US"), color: C.s2, title: `${label}: ${v}` }))} />
          </div>
          <Cap>The 1 Dec 2026 build. Groups are not species counts. Another 31,771 short barcodes were placed
            onto the tree, which has been rebuilt about 20 times since 30 Sep.</Cap>
        </Card>
      </div>
    </Wrap>
  );
}
