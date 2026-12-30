// Types and calls for the MycoMap Vision API (`mv serve`, proxied at /api).

import type { FindContextView } from "./findContext";
import type { Answered } from "./keptRun";
import type { PublishedBenchmark } from "./compareView";
import type { Experiment, ExperimentSummary } from "./experiments";
import type { InatView } from "./inatSuggestions";
import type { EarlyPhotos } from "./earlyPhotos";
import type { SpeciesPages } from "./speciesPages";
import { modelName, modelTooltip, sendWaitingInLine } from "./publicView";
import { rememberSignedIn } from "./visitor";

export type Rank = "family" | "genus" | "species";
export const RANKS: Rank[] = ["family", "genus", "species"];

/** The place lane's far-find cue for one name (reserved in docs/api.md): present only when a
 *  place or date was given and a model with a range-and-season score ran. */
export interface PlaceCue {
  nearest_record_km?: number | null;
  in_season?: boolean | null;
  far_from_known?: boolean | null;
  /** The server's own wording, for other API clients; the page builds its lines (answer.placeCue). */
  note?: string | null;
}

/** Often confused with (docs/api.md §4): on a species name people often get wrong, what DNA
 *  said instead on mycomap.org's DNA-checked iNat finds called that name. Absent otherwise. */
export interface ConfusedWith {
  /** At most 3, most finds first. */
  names: { name: string; finds: number }[];
  /** DNA-checked finds called this name, and how many DNA said were another species. */
  called: number;
  wrong: number;
  /** The line to show under the name, worded by the server. */
  note: string;
}

export interface Candidate {
  name: string;
  score: number;
  /** null when the chance is withheld: the photos may not show a fungus (the gate). */
  confidence: number | null;
  reference_records: number;
  place?: PlaceCue;
  confused_with?: ConfusedWith;
}

export interface Specimen {
  observation_id: string;
  /** What the record is named, at the finest rank it has (its species, else genus or family). */
  name?: string;
  /** "" when the record is named only to genus or higher: then it has no species page. */
  species: string;
  genus: string;
  family: string;
  similarity: number;
  matched_query_photo: number;
  photo_url: string | null;
  photo_owner: string | null;
  /** True when the record has photos but none may be shown here (all rights reserved,
   *  and the photographer hasn't given permission). */
  photo_withheld: boolean;
  /** Where the record is from: "inat" or "mo" (Mushroom Observer). */
  source?: string;
  /** The record's id at its source (the MO observation number for "mo:<n>"). */
  source_id?: string;
  /** The record's page at its source (iNat or Mushroom Observer). */
  record_url?: string | null;
  /** The iNat page, for iNat records only (older servers send it for every record). */
  inat_url: string | null;
  species_url: string | null;
  /** Set (true) only in a signed-in person's own answer, on a record they collected. */
  yours?: boolean;
}

/** The signed-in person's own DNA-verified records among the references (Steve,
 *  2026-10-18), sent only to that person. Absent: signed out, or mycomap.org couldn't be read. */
export interface Yours {
  /** False: no iNaturalist or Mushroom Observer account connected on mycomap.org. */
  linked: boolean;
  /** How many of the person's records are in the reference. */
  records: number;
  /** The most alike first, at most 6. */
  specimens: Specimen[];
}

/** Where one photo, scored on its own, puts the answer from all the photos together. */
export interface OverallPlace {
  name: string;
  /** 1 = this photo alone agrees with the overall answer. */
  position: number;
  confidence: number | null;
}

/** The not-a-fungus gate: whether a photo, or the whole find, looks like a fungus. */
export type GateVerdict = "fungus" | "unsure" | "not_fungus";

export interface PhotoGate {
  verdict: GateVerdict;
  /** BioCLIP 2's zero-shot chance that the photo shows a fungus. */
  p_fungus: number;
  message: string | null;
  /** Set when a photo not judged a fungus looks like an in-scope class ("slime": a slime mould). */
  looks_like?: string;
}

export interface FindGate {
  verdict: GateVerdict;
  message: string | null;
  /** What a find not judged a fungus looks like ("slime": a slime mould), or null. */
  looks_like?: string | null;
  /** Photos (0-based) left out of the answer because they don't look like a fungus. */
  left_out: number[];
  photos: PhotoGate[];
}

/** A photo's type (phototypes.py): "specimen" for an ordinary photo of the fungus. */
export interface PhotoType {
  type: string;
  p: number;
  /** How often such a tag was right when checked by eye; null for a specimen photo. */
  band: "high" | "medium" | "low" | null;
  /** The chip's words, or null for no chip. */
  label: string | null;
  /** Left out of the answer (a micrograph or label photo, high band). */
  left_out: boolean;
  /** Counted although its type would have left it out (the request's `include`). */
  included: boolean;
}

/** What the photo-type tags did to an answer; missing when the server tags no photos. */
export interface PhotoTypes {
  left_out: number[];
  included: number[];
  /** Every photo would have been left out, so none was. */
  kept_all: boolean;
  photos: (PhotoType | null)[];
}

/** What the model says from one of your photos on its own. */
export interface PhotoResult {
  /** Index into the photos sent (0-based). */
  photo: number;
  ranks: Record<Rank, Candidate[]>;
  overall_top: Record<Rank, OverallPlace | null>;
  specimens: Specimen[];
  /** Missing when the gate didn't run. */
  gate?: PhotoGate;
  /** Missing when the server tags no photos. */
  photo_type?: PhotoType | null;
  /** In a fungus find, a photo left out as no fungus (the host tree, the moss) that the general
   *  names of life are sure of (life.py); missing otherwise. */
  ecology?: EcologyNote | null;
}

/** A name from the general names of life (life.py): BioCLIP 2.5, never MycoMap Vision. */
export interface LifeName {
  name: string;
  common_name: string | null;
  inat_taxon_id?: number | null;
  kind?: string;
}

/** What the general names of life make of a find with no fungus in it (otherLife.ts). */
export interface OtherLife {
  /** The finest rank the photos support, or null. */
  answer: (LifeName & { rank: string }) | null;
  likely_genus: (LifeName & { sure: boolean }) | null;
  suggestions: (LifeName & { recorded_there: boolean | null })[];
  summary: string;
  /** The state or province the names were ranked for, or null. */
  region: string | null;
}

/** One photo's Ecology note: the genus the general names are sure of, and the species when sure. */
export interface EcologyNote {
  kind: string;
  genus: LifeName;
  species: LifeName | null;
}

/** The names worth considering at one rank, and how often such a list held the right
 *  one in the model's newest test (likely.py). */
export interface LikelySet {
  coverage: number;
  /** The same, measured on records the list was not fitted on. */
  checked_coverage: number | null;
  names: { name: string; confidence: number; reference_records: number; place?: PlaceCue;
           confused_with?: ConfusedWith }[];
  /** True when more names qualified than are listed. */
  capped: boolean;
}

export interface IdentifyResult {
  model: { backbone: string; method: string };
  reference: { records: number; species: number; photos: number };
  photos: number;
  /** The answer from all photos together (each photo's scores averaged). */
  ranks: Record<Rank, Candidate[]>;
  /** Missing for a model not yet calibrated with likely sets. */
  likely?: Partial<Record<Rank, LikelySet>>;
  specimens: Specimen[];
  /** Only in a signed-in person's own answer; `specimens` then leaves their records out. */
  yours?: Yours;
  per_photo: PhotoResult[];
  /** Ask for more photos before anything else (photoadvice.py; Steve, 2026-11-29): one photo
   *  with no species at 90% or more, or only habitat photos. Missing from older answers. */
  photo_request?: { why: "one_photo" | "habitat_only"; text: string } | null;
  hints: string[];
  species_url: string | null;
  confidence_note: string;
  /** null when the gate didn't run (a backbone it can't read, or no gate saved). */
  gate?: FindGate | null;
  /** True when no chance is stated anywhere: the gate isn't sure this is a fungus. */
  confidence_withheld?: boolean;
  /** Photo types, and the photos they left out; missing when the server tags no photos. */
  photo_types?: PhotoTypes;
  /** Per rank, the top name from the photos alone when the place and date changed it
   *  (reserved for the place lane). */
  photo_only_top?: Partial<Record<Rank, string>>;
  /** Whether a place/date prior was applied, and by which method (place lane). */
  prior?: { applied: boolean; method: string };
  /** The general names of life for a find with no fungus in it, or a slime mould; missing
   *  when the server doesn't name other life, or for any other find. */
  other_life?: OtherLife | null;
}

export interface Where {
  lat?: string;
  lng?: string;
  observedOn?: string;
  /** Set while the place / date shown is the one read from photo N (1-based), not typed. */
  placeFromPhoto?: number;
  dateFromPhoto?: number;
  /** Set while the place shown is the phone's current location ("Use my current location"). */
  placeFromDevice?: boolean;
  /** Set while the place shown was picked on the map (components/LocationPicker.tsx). */
  placeFromMap?: boolean;
}

export interface ContextUsed {
  latitude: number | null;
  longitude: number | null;
  observed_on: string | null;
  place_from: "entered" | "photo" | "observation" | null;
  date_from: "entered" | "photo" | "observation" | null;
}

export interface ModelsInfo {
  backbones: {
    backbone: string;
    spec: string;
    note: string;
    embedded_photos: number;
    photos_per_second: number | null;
    /** A fine-tuned model learned from records validated up to this date (ISO). */
    trained_through?: string | null;
  }[];
  methods: string[];
  ready: string[];
  /** What an identification uses when no method is named (MV_DEFAULT_METHOD). */
  default_method?: string;
  /** Most models one identification may run on this server (null: no limit). */
  max_models?: number | null;
  /** The model an identification that names none uses (MV_DEFAULT_BACKBONE), when the
   *  server names one; absent: the first ready one. */
  default_backbone?: string;
  /** False while that named default is not served here (nothing stands in for it). */
  default_ready?: boolean;
  /** The model the site's visitors (and the app) get when they name none
   *  (MV_SITE_DEFAULT_BACKBONE), when the server names one: the Identify page selects it
   *  first. Absent: default_backbone, as before. */
  site_default_backbone?: string;
  /** False while that site default is not served here (nothing stands in for it). */
  site_default_ready?: boolean;
}

export interface Stats {
  records: number;
  records_north_america: number;
  label_conflicts: number;
  inat_ok: number;
  inat_missing: number;
  photos: number;
  photos_by_license: Record<string, number>;
  embedded: Record<string, number>;
  /** Whether photographers' answers are fresh enough to show photos; never their counts
   *  (research_public.permission_status). */
  permissions: {
    last_good_sync: string | null;
    last_attempt: { attempted_at: string; ok: boolean } | null;
    fresh_for_showing: boolean;
  };
  names: number;
  /** Names that are temporary codes: species known from DNA, not yet formally described. */
  names_provisional?: number;
  names_by_records: Record<string, number>;
  /** Projects that marked the reference records green. */
  projects?: number;
  /** People whose photos are in the reference records. */
  photographers?: number;
  /** Records DNA-verified in the week to the newest validation (ISO dates). */
  recent_week?: { records: number; from: string; through: string } | null;
  /** Records validated on mycomap.org since the last nightly read and not held yet: what
   *  tonight's update adds (North America, one name). Null when it can't be counted. */
  waiting?: { records: number; since: string | null; as_of: string | null } | null;
}

export interface ScoreRun {
  id: number;
  comparison_id: string;
  backbone: string;
  method: string;
  cutoff: string;
  test_days: number;
  n_reference: number;
  n_test: number;
  record_set: string;
  species_top1: number | null;
  genus_top1: number | null;
  family_top1: number | null;
  species_top1_first_photo: number | null;
  code_version: string | null;
  created_at: string;
  /** The frozen dataset release the run was measured on; null for the live data (or a draft). */
  dataset_release?: string | null;
}

/** How often the right name was among the first k answers (k = 1, 3, 5, 10), over n records. */
export interface TopK { n: number; top1: number | null; top3: number | null; top5: number | null;
                        top10: number | null }
/** How it works' "How good is it" (GET /api/how-good, howgood.py): the served model's newest
 *  open run. A part its report lacks is null; never a sealed-test run. */
export interface HowGood {
  run: { id: number; backbone: string; method: string; cutoff: string; test_days: number;
         n_test: number; n_reference: number } | null;
  top1?: { species: number | null; genus: number | null; family: number | null };
  top_k?: ({ k: number[] } & Partial<Record<Rank, TopK | null>>) | null;
  /** Species by how many DNA-verified records the true species has (bands "0" … "100+"). */
  species_by_depth?: (TopK & { band: string })[] | null;
  /** The same records answered from their first photo only, beside all their photos. */
  first_photo?: { n: number; first_photo_top1: number; all_photos_n: number | null;
                  all_photos_top1: number | null } | null;
  inat?: { method: string; n_test: number | null; species_top1: number | null;
           genus_top1: number | null; family_top1: number | null } | null;
}
/** Right first at one rank over n records, with the 95% range (Wilson) when n > 0. */
export interface RankScore { right: number; n: number; top1: number | null; ci95: [number, number] | null }
/** One UTC day of a newer model's scores since its training cut (GET /api/daily-scores). */
export interface ScoreDay {
  day: string;
  records: number;
  photos: number;
  species: RankScore;
  genus: RankScore;
  family: RankScore;
  rolling_7_days: { records: number; species: RankScore; genus: RankScore; family: RankScore };
  /** False for the day the nightly is still on: more of its records may come. */
  complete: boolean;
}
/** Species right within the first k by the true species' reference records at the cut; a band
 *  with too few records (`too_few`, under `min_band_records`) has no rates. */
export interface DepthBand { band: string; n: number; top1: number | null; top3: number | null;
                             top5: number | null; top10: number | null; too_few: boolean }
/** A newer model scored on every record first green after its training cut (daily_scores.py):
 *  its first answer about each, measured as v1's numbers are (photos + place and date),
 *  aggregates only. */
export interface ModelScores {
  id: string;
  backbone: string;
  method: string;
  /** The training cut: every record green up to it was trained on. */
  trained_through: string;
  /** "photos + place and date", as v1's How it works numbers. */
  context: string;
  answer_key?: string | null;
  as_of: string | null;
  records: number;
  new_photos: number;
  with_place?: number;
  with_date?: number;
  min_band_records?: number;
  days: ScoreDay[];
  cumulative: { from: string; through: string; records: number; photos: number;
                species: RankScore; genus: RankScore; family: RankScore } | null;
  rolling_7_days: { through: string; records: number; species: RankScore; genus: RankScore;
                    family: RankScore } | null;
  /** The right name within the first k, over the records since training. */
  top_k: ({ k: number[] } & Record<Rank, TopK>) | null;
  species_by_depth: DepthBand[] | null;
  left_out?: Record<string, number>;
}
/** Which models the v1 / v2 dropdowns offer (v1 always: its numbers are /api/how-good's), the
 *  one to show first, and each newer model's scores. */
export interface DailyScores {
  public: boolean;
  available: string[];
  default: string;
  models: Record<string, ModelScores>;
}
/** One UTC day's average seconds per photo (GET /api/speed/daily); never how many photos. */
export interface SpeedDay { day: string; seconds_per_photo: number }

export type BucketScores = Record<string, { n: number; top1: number; top5: number }>;
export interface GroupScore { name: string; n: number; species_top1: number | null; genus_top1: number | null }
export type EvalResult = Record<Rank, BucketScores> & {
  /** By observer only for a signed-in member (research_public.run_report): it names people. */
  groups?: { project: GroupScore[]; observer?: GroupScore[] };
};
export interface RunReport {
  backbone: string;
  method: string;
  all_photos: EvalResult;
  first_photo_only: EvalResult;
  // External baselines (iNat) add these.
  species_names_inat_knows?: number;
  species_by_observed_year?: Record<string, { n: number; top1: number; top5: number } | null>;
  /** The reference's species per depth band (evaluate.reference_species_of), when known. */
  reference_species?: { answer_key: string; records: number; species: number; bands: Record<string, number> } | null;
}

const METHOD_LABEL: Record<string, string> = {
  nearest: "nearest specimen",
  "species-mean": "species average",
  "nearest+mean": "nearest + species average",
  "nearest+mean+place": "nearest + species average + place and date",
  "nearest+mean-records-balanced": "nearest + species average, by specimen",
  "nearest+mean-records-balanced+place": "nearest + species average, by specimen + place and date",
  "nearest-mix": "nearest specimen, photo votes",
  "vision-max": "photo only, best photo",
  "combined-max": "with location, best photo",
  linear: "trained classifier",
  "ft-head": "the fine-tune's own classifier",
  hybrid: "classifier + nearest specimen",
  "linear+prior": "trained classifier + range and season",
  "hybrid+prior": "classifier + nearest + range and season",
  "nearest+prior": "nearest specimen + range and season",
  "species-mean+prior": "species average + range and season",
};

/** Human names for scoreboard rows: iNat's model and our methods in plain words. */
export function modelLabel(backbone: string, method: string): { name: string; how: string; tip: string } {
  return { name: modelName(backbone), how: METHOD_LABEL[method] ?? method, tip: modelTooltip(backbone) };
}

/** An API refusal, with its HTTP status (401: sign in). */
export class ApiError extends Error {
  constructor(readonly status: number, message: string) {
    super(message);
  }
}

/**
 * POST with upload progress, which fetch can't report. Answers a standard Response so the
 * caller treats it like fetch's. Falls back to fetch where XMLHttpRequest is missing.
 */
function postWithProgress(url: string, body: FormData, onSent?: (fraction: number) => void): Promise<Response> {
  if (typeof XMLHttpRequest === "undefined") return fetch(url, { method: "POST", body });
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", url);
    xhr.responseType = "blob";
    onSent?.(0);
    xhr.upload.onprogress = (e) => { if (e.lengthComputable && e.total) onSent?.(Math.min(1, e.loaded / e.total)); };
    xhr.upload.onload = () => onSent?.(1);
    xhr.onload = () => {
      const headers = new Headers();
      xhr.getAllResponseHeaders().trim().split(/[\r\n]+/).forEach((line) => {
        const i = line.indexOf(":");
        if (i > 0) headers.append(line.slice(0, i).trim(), line.slice(i + 1).trim());
      });
      // 204/304 can't carry a body in a Response.
      const empty = xhr.status === 204 || xhr.status === 304;
      resolve(new Response(empty ? null : xhr.response, { status: xhr.status, statusText: xhr.statusText, headers }));
    };
    xhr.onerror = () => reject(new TypeError("Network error: the photos couldn't be sent. Check your connection and try again."));
    xhr.ontimeout = xhr.onerror;
    xhr.send(body);
  });
}

async function getJson<T>(url: string): Promise<T> {
  const res = await fetch(url);
  if (!res.ok) throw new ApiError(res.status, await errorText(res));
  return res.json() as Promise<T>;
}

/** POST JSON (or nothing) with the site session cookie, as the signed-in GETs send it. */
async function postJson<T>(url: string, body?: unknown, init: { keepalive?: boolean } = {}): Promise<T> {
  const res = await fetch(url, {
    method: "POST",
    credentials: "same-origin",
    ...(init.keepalive ? { keepalive: true } : {}),
    headers: body === undefined ? undefined : { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (!res.ok) throw new ApiError(res.status, await errorText(res));
  return res.json() as Promise<T>;
}

async function errorText(res: Response): Promise<string> {
  if (res.status === 401) return "Sign in with your mycomap.org account to use this.";
  try {
    const body = await res.json();
    return typeof body.detail === "string" ? body.detail : `HTTP ${res.status}`;
  } catch {
    return `HTTP ${res.status}`;
  }
}

/** One cell row of the answered-before-the-verdict table: top 1/3/5/10 rates; top 10 only
 *  over answers kept ten deep (`n_top10`). */
export interface EarlyTopK {
  n: number;
  top1: number | null;
  top3: number | null;
  top5: number | null;
  top10: number | null;
  n_top10: number;
}

/** Answered before the DNA verdict (GET /api/early-answers; early_answers.py): aggregates per
 *  model and context, never a record. */
export interface EarlyAnswersGroup {
  backbone: string;
  method: string;
  context: "photos + place/date" | "photos only";
  answers: number;
  scored: number;
  awaiting_verdict: number;
  /** Signed in only: answers held back for the paper's sealed test. */
  sealed?: number;
  asked_by: Record<string, number>;
  left_out: Record<string, number>;
  answered: { from: string | null; through: string | null };
  validated: { from: string | null; through: string | null };
  top_k: Record<string, EarlyTopK>;
  species_by_true_species_reference_records: Record<string, { n: number; top1: number | null; top5: number | null }>;
  inat_cv: { status: string };
}

export interface Me {
  signin: "off" | "identify" | "all";
  user: { id: string; name: string | null } | null;
  /** Parts of the site this server has switched on. */
  features?: { where_looked?: boolean };
}

// --- Human Feedback (/feedback): places where Vision and the reference data disagree ---------

/** Who may review, by the mycomap.org site role (Steve, 2026-11-20): Contributors and up every
 *  item of both tabs; any other signed-in account the Photos tab, its photos anyone may see. */
export interface FeedbackMe {
  /** null for a signed-out visitor (read-only). */
  user: { id: string; name: string | null } | null;
  /** Signed out: browses the Photos tab, decides nothing (feedback_public.py). */
  read_only?: boolean;
  /** Contributor, Lab Contributor, Project Leader or admin: the Taxonomy tab is theirs. False
   *  for everyone else; absent from a server older than the rule (then shown as before). */
  taxonomy?: boolean;
  /** Every photo is shown to them, all-rights-reserved ones included (Contributors and up). */
  all_photos?: boolean;
  admin: boolean;
  /** mycomap.org's staff flag: BLAST links open the admin results form. */
  staff?: boolean;
  /** Color the parts is open to this viewer here (staff, where the server turns it on). */
  color_parts?: boolean;
  projects: string[];
}

/** Where a decision takes effect: a change on mycomap.org, in Vision, or a note only. */
export type FeedbackApplies = "org" | "vision" | "note";

export interface FeedbackOption {
  code: string;
  label: string;
  applies: FeedbackApplies;
  /** The decision needs a value, e.g. the name to rename to. */
  needs_value: boolean;
  /** The kind of Name Update this decision opens on mycomap.org (a whole-name decision), or
   *  null for one that opens none (feedback_org.py). */
  name_update?: "respelling" | "accepted_name" | "rename" | "same_taxon" | null;
  /** Options shown under one heading (e.g. "Duplicate observation"), with a short name there
   *  and a line on what the choice does; `label` stays the whole decision. */
  group?: string | null;
  short?: string | null;
  hint?: string | null;
}

export interface FeedbackType {
  type: string;
  title: string;
  about: string;
  shows: string[];
  granularity: string;
  model_flagged: boolean;
  /** The page section the queue belongs to: "cleanup" or "validation". */
  section: FeedbackSection;
  /** Reviewed blind: Vision's answer is hidden on open items unless the reviewer asks. */
  blind: boolean;
  options: FeedbackOption[];
}

/** The page's two parts: mechanical fixes a rule found, and is the record's label right. */
export type FeedbackSection = "cleanup" | "validation" | (string & {});

export interface FeedbackSummary {
  type: string;
  title: string;
  about: string;
  granularity: string;
  model_flagged: boolean;
  section: FeedbackSection;
  blind: boolean;
  open: number;
  decided: number;
  /** Photo queues only: the observations their open / fully decided photos are in. */
  records_open?: number;
  records_decided?: number;
  /** A queue shown as two lists (name_writing_split: "format" and "look"), each counted. */
  lists?: Partial<Record<WritingList, { open: number; decided: number }>>;
}

/** "One name, several writings" in two lists (writing_split.py): "format" only an old way of
 *  writing a code, fixed on mycomap.org's Names to fix; "look" needs a person. */
export type WritingList = "format" | "look";

/** One writing of a name_writing_split item: the seed's count and the records Vision serves
 *  under it now, exactly as written (null when Vision cannot tell). */
export interface WritingNow {
  name: string;
  seeded: number | null;
  records: number | null;
  /** The writing to keep (the item's proposal). */
  keep: boolean;
}

export type FeedbackStatus = "open" | "decided";

/** One queue item. Some fields are for the analysis only and are never shown to reviewers. */
export interface FeedbackItem {
  id: number;
  item_type: string;
  subject: string;
  granularity: string;
  rule: string;
  model_flagged: boolean;
  /** A label check still open: Vision's answer, the rule and the outcome are withheld
   *  until the reviewer decides (the server's reviewer_view). */
  masked?: boolean;
  blind?: boolean;
  hidden_until_decided?: boolean;
  /** iNat numbers ("123") or "mo:45". */
  record_keys: string[];
  /** The records' public pages, absolute. */
  links: string[];
  current: string | null;
  proposed: string | null;
  evidence: Record<string, unknown>;
  projects: string[];
  records: number;
  status: FeedbackStatus;
  seed?: string;
  /** On a masked item: this person's own "Show Vision's answer", or null. */
  revealed?: Revealed | null;
  /** Epoch seconds (or ISO). */
  created_at: number | string;
  /** The row's chip for the latest decision's Name Update on mycomap.org (lists only). */
  org_chip?: OrgChip | null;
  /** name_writing_split: its list, why (format, spacing, number, described, rank, name_or_code,
   *  other), each writing now, and the proposal's records; `proposed` is in MycoMap's current
   *  format, `proposed_seeded` what the seed proposed when that differs. */
  list?: WritingList;
  list_reason?: string;
  writings?: WritingNow[];
  proposed_records?: number | null;
  proposed_seeded?: string | null;
}

/** A whole-name decision's Name Update on mycomap.org, as Vision last read it. */
export type OrgRequestStatus = "not_sent" | "not_taken" | "searching" | "waiting" | "running" | "done"
  | "needs_attention" | "refused" | "declined" | "withdrawn";

export interface OrgChip {
  text: string;
  tone: "good" | "bad" | "busy" | "quiet";
}

export interface OrgStep {
  step: "sent" | "searched" | "waiting" | "done";
  state: "done" | "current" | "todo" | "stopped";
  label: string;
}

export interface OrgRequest {
  status: OrgRequestStatus;
  request_id: number | null;
  /** Name Update on mycomap.org, opened in a new tab. */
  url: string | null;
  note: string | null;
  totals: { total?: number; fixed?: number; set_aside?: number; problems?: number; to_fix?: number };
  declined_by: string | null;
  declined_reason: string | null;
  old_names: string[];
  new_name: string | null;
  /** Epoch seconds. */
  sent_at: number | null;
  checked_at: number | null;
  steps: OrgStep[];
  chip: OrgChip;
  can_send: boolean;
  can_check: boolean;
}

/** What saving a decision would ask mycomap.org for, before it is saved. */
export type OrgPreview = { opens: false } | {
  opens: true;
  kind: string;
  old_names: string[];
  new_name: string;
  warnings: string[];
  records: Record<string, number | null>;
};

export interface FeedbackDecision {
  id: number;
  decision: string;
  value: string | null;
  note: string | null;
  photo_keys: string[];
  applies: FeedbackApplies;
  by_user: string;
  by_name: string | null;
  at: number | string;
  applied: number | boolean;
}

export type Top5 = [string, number][];

/** Vision's answer for a blind item, shown when the reviewer chose to see it ("Show Vision's
 *  answer"); `reason` says why when it is not available. */
export interface RevealedAnswer {
  available: boolean;
  top5: Top5;
  reason: string | null;
}

/** This person's own reveal of a blind item: when, and what Vision answered. */
export interface Revealed {
  at: number | string;
  answer: RevealedAnswer;
}

export interface FeedbackRefresh {
  at: number | string;
  name_now: string | null;
  top5: Top5;
  still_disagrees: boolean | number | null;
}

/** Where a sequence's BLAST link opens for this viewer, chosen by the server: the admin
 *  results form for staff, the public job page otherwise. */
export interface BlastLink {
  href: string;
  kind: "admin" | "public";
}

export interface LiveSequence {
  id: number | string;
  category_id?: number | string | null;
  trash?: boolean | number | null;
  name: string | null;
  length: number | null;
  approved?: boolean | number | null;
  flags?: unknown;
  genbank?: string | null;
  url: string | null;
  blast: { job_id?: string | number | null; url?: string | null; results_url?: string | null;
           saved_at?: string | number | null } | null;
  blast_link?: BlastLink | null;
}

/** A record as mycomap.org holds it now (or `unavailable` when it did not answer). */
export interface LiveRecord {
  record_key: string;
  unavailable?: boolean;
  name?: string | null;
  source?: string | null;
  projects?: { id: string | number; status: string | null; name: string | null }[];
  links?: { validate?: string[]; name_update?: string | null };
  sequences?: LiveSequence[];
}

/** An open name item whose rename mycomap.org has already made: no record Vision serves
 *  carries its old names (feedback_org.already_done). Null when it does not apply. */
export interface AlreadyDone {
  done: boolean;
  old_names: string[];
  new_name: string | null;
  /** Records Vision serves under each name. */
  records: Record<string, number | null>;
}

export interface FeedbackItemDetail extends FeedbackItem {
  decisions: FeedbackDecision[];
  refreshes: FeedbackRefresh[];
  already_done?: AlreadyDone | null;
  live?: LiveRecord[];
  org_request?: OrgRequest | null;
  /** A record pair's photos, per record key (empty when Vision holds none of that record). */
  photos?: Record<string, PairPhoto[]>;
}

/** Where one copy of a pair is, as its own site (MO, iNat) lists it: text, never a point. */
/** An iNaturalist taxon as a name item shows it (name_context.py). */
export interface InatTaxon {
  id: number;
  name: string;
  rank: string | null;
  active: boolean;
  observations: number | null;
  changes: number | null;
  url: string;
}

/** How iNaturalist holds one name: its taxon, the current taxa an inactive one points to, and
 *  active taxa of the same name written another way. not_asked: linked to iNat's search. */
export interface InatName {
  status: "active" | "inactive" | "not_found" | "unavailable" | "not_asked";
  asked: string;
  taxon: InatTaxon | null;
  current: InatTaxon[];
  near: InatTaxon[];
  search_url: string;
}

export type NameRole = "records" | "proposed" | "synonym list";

export interface NameContextEntry {
  name: string;
  roles: NameRole[];
  inat: InatName;
  about: string;
}

export interface NameContext {
  names: NameContextEntry[];
  synonyms: { status: "ok" | "unavailable" | "none"; rows: { retired: string; accepted: string }[]; more: number };
}

export interface PairPlace {
  site: "MO" | "iNat";
  text: string | null;
  /** ok: text is the place; none: the site lists none; unavailable: it did not answer now. */
  status: "ok" | "none" | "unavailable";
}

/** A photo of one record of a pair, as ReviewPhotos.for_viewer gives it. */
export type PairPhoto = Pick<ReviewPhoto, "photo_key" | "position" | "license_class" | "shown" | "thumb"
                             | "full" | "hidden_reason">;

export interface RefreshedRecord {
  record_key: string;
  name_now: string | null;
  vision: { available: boolean; reason?: string; model?: string; top5?: Top5 };
  still_disagrees: boolean | null;
}

export interface FeedbackDecisionBody {
  decision: string;
  value?: string;
  note?: string;
  photo_keys?: string[];
}

// --- The photo review: the "Photos that show no specimen" queue, a record at a time ---------

export type PhotoReviewTab = "micrograph" | "slip" | "habitat" | "people" | "gate" | "uv" | "tree" | "drawing"
  | "chemical" | "spore_print" | "dried" | "specimen" | "other" | "all";
/** Tagger v2's confidence bands (by-eye precision: high >= 85%, medium 50-85%, low below), and
 *  the bottom band very_low below low (Steve, 2026-11-01): a tagger's least likely photos. */
export type PhotoBand = "high" | "medium" | "low" | "very_low";
export type PhotoBandFilter = PhotoBand | "all";
/** "disagreement": the rescoring audit's sort, on a tab's Decided Summary only (lib/photoAudit.ts). */
export type PhotoReviewSort = "p" | "p_asc" | "flagged" | "disagreement";
/** What became of a decided photo's flag in the tab (Steve, 2026-10-30; photo_review.outcome_of):
 *  left out for the tab's reason, kept, left out for another reason, or in the tab only by the
 *  reason a person gave (never flagged for it). */
export type PhotoOutcome = "as_flagged" | "included" | "moved" | "not_flagged";
/** The Outcome filter's codes: the outcomes, and the rescoring audit's "high_not_in_tab" (decided
 *  photos not in the tab that the audit scores high for it; lib/photoAudit.ts). */
export type PhotoOutcomeCode = PhotoOutcome | "high_not_in_tab";
export type PhotoOutcomeFilter = PhotoOutcomeCode | "all";
/** The Decided view's Category box (Steve, 2026-11-20; photo_review.SHOWS): photos still in the
 *  tab's category (left out for its reason), or moved to other categories (another reason, or kept). */
export type PhotoShow = "stayed" | "left";
export type PhotoShowFilter = PhotoShow | "all";

/** Why a rule flagged a photo: its tab, the probe or view, its p, and how strongly it counts. */
export interface PhotoFlag {
  tab: string;
  kind: string;
  p: number | null;
  strength: number;
}

/** One photo of a record, as this reviewer may see it: by its public URL, Vision's own copy
 *  (reviewers of the item only, `private`), or a placeholder (`hidden`, no URL at all). */
export interface ReviewPhoto {
  photo_key: string;
  position: number | null;
  license_class?: string;
  shown: "public" | "private" | "hidden";
  thumb?: string;
  full?: string;
  hidden_reason?: string;
  flagged: boolean;
  /** Flagged for the tab being shown (every flagged photo in "all"). */
  in_tab: boolean;
  item_id: number | null;
  flags: PhotoFlag[];
  /** The reason a flagged photo's exclusion starts at (its flag for the open tab, else its
   *  strongest); null for an unflagged photo. */
  suggested_reason: string | null;
  /** How an open photo starts: "keep" when tagger v2 reads it as a specimen photo, else
   *  "exclude", in every band. Absent from older servers: treat as "exclude". */
  suggested_decision?: "keep" | "exclude" | null;
  /** Tagger v2's band for the photo, when it has a v2 flag. */
  band?: PhotoBand | null;
  status: FeedbackStatus | null;
  /** What became of its flag in the tab shown; null while open. Absent from older servers. */
  outcome?: PhotoOutcome | null;
  decision: { decision: string; reason: string | null; by: string | null } | null;
}

export interface ReviewRecord {
  record_key: string;
  label: string;
  /** The record's public page. */
  link: string;
  tab: PhotoReviewTab;
  strongest: number;
  flagged_in_tab: number;
  photos: ReviewPhoto[];
}

export interface PhotoReviewTabCount {
  code: Exclude<PhotoReviewTab, "all">;
  title: string;
  open: number;
  decided: number;
  /** Open photos of the tab by tagger v2 band. */
  bands?: Record<PhotoBand, number>;
}

export interface PhotoReviewPage {
  tabs: PhotoReviewTabCount[];
  total: number;
  /** The records each outcome would keep, every other filter as asked. Absent from older servers. */
  outcomes?: Record<PhotoOutcome, number>;
  /** The records each Category choice would keep. Absent from older servers. */
  shows?: Record<PhotoShow, number>;
  reasons: { code: string; label: string }[];
  records: ReviewRecord[];
}

export interface PhotoReviewDecisionBody {
  photos: { photo_key: string; decision: "keep" | "exclude"; reason?: string }[];
  note?: string;
}

export interface PhotoReviewDecided {
  decided: number;
  added: number;
  record: ReviewRecord | null;
}

// --- The photo review's Summary view: the flagged photos alone, one tile each ---------------

/** One flagged photo of the Summary view (GET /api/feedback/photo-review/flagged), with its
 *  record's name and link, its flags, the reason its exclusion starts at, and how this reviewer
 *  may see it (the same rule as the record view's photos). `position` counts from 0. */
export interface FlaggedTile {
  item_id: number;
  photo_key: string;
  record_key: string;
  label: string;
  link: string;
  flags: PhotoFlag[];
  strength: number;
  suggested_reason: string | null;
  /** How an open photo starts: "keep" when tagger v2 reads it as a specimen photo, else
   *  "exclude", in every band. Absent from older servers: treat as "exclude". */
  suggested_decision?: "keep" | "exclude" | null;
  /** Tagger v2's band for the photo, when it has a v2 flag. */
  band?: PhotoBand | null;
  status: FeedbackStatus;
  /** What became of its flag in the tab shown; null while open. Absent from older servers. */
  outcome?: PhotoOutcome | null;
  decision: { decision: string; reason: string | null } | null;
  /** The rescoring audit's score for the tab shown (decided photos, when a run is loaded). */
  audit?: PhotoAudit | null;
  /** Listed by "High score, not in this tab": never flagged for the tab nor left out for it. */
  not_in_tab?: boolean;
  shown: "public" | "private" | "hidden";
  thumb?: string;
  full?: string;
  hidden_reason?: string;
  position: number | null;
  license_class?: string | null;
  license_code: string | null;
  owner_login: string | null;
  record_photos: number | null;
}

/** A decided photo's score from the rescoring audit (photo_audit.py): `p` from a model that never
 *  trained on the photo, `p_image` the image alone (the tabs that also weigh who took the photo),
 *  the served tagger's `comparator_p`, and how strongly `p` disagrees with the decision. */
export interface PhotoAudit {
  tab: string;
  p: number;
  p_image: number | null;
  comparator: string | null;
  comparator_p: number | null;
  disagreement: number;
  high: number;
}

/** The rescoring audit loaded now: its run and the tabs it scored. */
export interface PhotoAuditInfo {
  run: { run_id: string; loaded_at: number; rows: number; items: number } | null;
  tabs: { code: string; high: number; comparator: string | null }[];
}

export interface FlaggedPage {
  total: number;
  offset: number;
  /** The photos each outcome would keep, every other filter as asked. Absent from older servers.
   *  "high_not_in_tab" only with an audit for the tab. */
  outcomes?: Record<PhotoOutcome, number> & { high_not_in_tab?: number };
  /** The photos each Category choice would keep. Absent from older servers. */
  shows?: Record<PhotoShow, number>;
  reasons: { code: string; label: string }[];
  tiles: FlaggedTile[];
}

// --- Recovered labels: specimen crops proposed on photos excluded as field slips ------------

/** One proposed crop: a box on the ORIGINAL photo's pixels [left, top, right, bottom], the
 *  specimen cluster's share of the photo, and its saved decision (none while open). */
export interface RecoveredCrop {
  n: number;
  box: [number, number, number, number];
  /** The detector's box, when a reviewer has since moved or resized it (box is then theirs). */
  proposed?: [number, number, number, number];
  area: number;
  decision?: "include" | "reject" | null;
  /** Shows only the slip's printed logo: left out of Vision unless a reviewer includes it. */
  logo?: boolean;
}

/** A photo a person excluded as a field slip, with the crops the detector proposes. */
export interface RecoveredTile {
  item_id: number;
  photo_key: string;
  record_key: string;
  label: string;
  link: string;
  /** The tagger's slip p when the photo was seeded, and its tranche (lib/recoveredLabels). */
  slip_p: number | null;
  tranche: string;
  width: number;
  height: number;
  specimen_area: number;
  crops: RecoveredCrop[];
  status: FeedbackStatus;
  /** False once a person kept the photo, or left it out for another reason: its crops are
   *  then not used. */
  still_excluded: boolean | null;
  /** The photo's exclusion reason now (photo review REASONS), "keep" when it is kept. */
  reason?: string | null;
  /** In the priority tranche (Steve, 2026-11-01): a photo of a record that every saved photo
   *  exclusion leaves with no photo; its rank in the list, its group, and whether its species
   *  would leave training entirely. Null when not in the list. */
  priority?: RecoveredPriority | null;
  shown: "public" | "private" | "hidden";
  thumb?: string;
  full?: string;
  hidden_reason?: string;
  license_code: string | null;
  owner_login: string | null;
}

export interface RecoveredPage {
  total: number;
  offset: number;
  /** The exclusion reasons a tile's picker offers (the photo review's). */
  reasons?: { code: string; label: string }[];
  tranches: { code: string; open: number; decided: number }[];
  /** The priority tranche's photos open and decided (not a slip band: its photos keep theirs). */
  priority?: { open: number; decided: number };
  tiles: RecoveredTile[];
}

export interface RecoveredPriority {
  rank: number;
  group: "slip_only" | "slip_and_other" | string;
  lost: boolean;
}

/** Photo views (Steve, 2026-10-21): one photo of the queue, with the tagger's suggested views
 *  (strongest first) and, once decided, the confirmed set. */
export interface PhotoViewTile {
  item_id: number;
  photo_key: string;
  record_key: string;
  label: string;
  link: string;
  status: FeedbackStatus;
  suggested: { view: string; p: number }[];
  confirmed: string[] | null;
  decision: { decision: string; views: string[] | null } | null;
  strength: number;
  shown: "public" | "private" | "hidden";
  thumb?: string;
  full?: string;
  hidden_reason?: string;
  position: number | null;
  license_code: string | null;
  owner_login: string | null;
  record_photos: number | null;
}

export interface PhotoViewsPage {
  tabs: { code: string; title: string; open: number; decided: number }[];
  total: number;
  offset: number;
  /** Every view a reviewer can set; `suggested` ones are the tagger's. */
  views: { code: string; label: string; suggested: boolean }[];
  tiles: PhotoViewTile[];
}

/** A photo's saved tag set, or "shows no specimen" (it goes to the exclusion review). */
export type PhotoViewDecision = { item_id: number; views: string[] } | { item_id: number; no_specimen: true };

/** One photo's decision in a Summary save; every exclusion carries a reason code. */
export interface PhotoBatchDecision {
  item_id: number;
  decision: "exclude" | "keep";
  reason?: string;
  note?: string;
}

export interface PhotoBatchBody {
  decisions: PhotoBatchDecision[];
  note?: string;
}

// --- The label review: the blind "Photos unlike the label" queue, a record at a time -------

export type LabelReviewOutcome = "exclude_photos" | "hard_example" | "rename";

/** One photo of a label-review card, shown by the same rule as the photo review's. */
export interface LabelReviewPhoto {
  photo_key: string;
  position: number | null;
  license_class?: string;
  shown: "public" | "private" | "hidden";
  thumb?: string;
  full?: string;
  hidden_reason?: string;
  /** Left out of Vision by the stored decision (always false on an open card). */
  excluded: boolean;
}

export interface LabelReviewDecision {
  decision: string;
  value: string | null;
  photo_keys: string[];
  note: string | null;
  by: string | null;
  at: number | string | null;
}

/** One record of the queue. An open card is masked: the record, its label and its photos
 *  only. `rule`, `evidence` and `decision` come only on a decided card. */
export interface LabelReviewCard {
  item_id: number;
  record_key: string;
  label: string;
  link: string;
  status: FeedbackStatus;
  masked: boolean;
  rule?: string | null;
  evidence?: Record<string, unknown>;
  decision?: LabelReviewDecision | null;
  /** On a masked card: this person's own "Show Vision's answer", or null. */
  revealed?: Revealed | null;
  photos: LabelReviewPhoto[];
}

export interface LabelReviewPage {
  total: number;
  reasons: { code: string; label: string }[];
  outcomes: { code: string; label: string; applies: FeedbackApplies; needs_value: boolean }[];
  records: LabelReviewCard[];
}

export interface LabelReviewDecisionBody {
  outcome: LabelReviewOutcome;
  photos: { photo_key: string; decision: "keep" | "exclude" }[];
  reason?: string;
  value?: string;
  note?: string;
}

/** The admins' change list, a TSV download (pending changes unless `all`). */
export const feedbackChangesUrl = (applies: "org" | "vision", all = false) =>
  `/api/feedback/changes.tsv?applies=${applies}&all=${all}`;

/** The photo review's filters, as both of its lists take them. */
export interface PhotoReviewQuery {
  tab: PhotoReviewTab; status: FeedbackStatus; sort?: PhotoReviewSort; q?: string; offset?: number;
  limit?: number; band?: PhotoBandFilter; outcome?: PhotoOutcomeFilter; show?: PhotoShowFilter;
}

/** The record view's query string (GET /api/feedback/photo-review). `outcome` is sent only when
 *  one is picked, so the other filters' queries are as they were. */
export function photoReviewQuery(p: PhotoReviewQuery & { min_flagged?: number }): string {
  const qs = new URLSearchParams({ tab: p.tab, status: p.status, sort: p.sort ?? "p", q: p.q ?? "",
                                   min_flagged: String(p.min_flagged ?? 1), band: p.band ?? "all",
                                   offset: String(p.offset ?? 0), limit: String(p.limit ?? 10) });
  if (p.outcome && p.outcome !== "all") qs.set("outcome", p.outcome);
  if (p.show && p.show !== "all") qs.set("show", p.show);
  return qs.toString();
}

/** The Summary's query string (GET /api/feedback/photo-review/flagged); `outcome` as above. */
export function photoFlaggedQuery(p: PhotoReviewQuery): string {
  const qs = new URLSearchParams({ tab: p.tab, status: p.status, sort: p.sort ?? "p", q: p.q ?? "",
                                   band: p.band ?? "all",
                                   offset: String(p.offset ?? 0), limit: String(p.limit ?? 150) });
  if (p.outcome && p.outcome !== "all") qs.set("outcome", p.outcome);
  if (p.show && p.show !== "all") qs.set("show", p.show);
  return qs.toString();
}

const fbItem = (id: number) => `/api/feedback/items/${encodeURIComponent(String(id))}`;

export const feedbackApi = {
  me: () => getJson<FeedbackMe>("/api/feedback/me"),
  catalogue: () => getJson<FeedbackType[]>("/api/feedback/catalogue"),
  summary: () => getJson<FeedbackSummary[]>("/api/feedback/summary"),
  items: (p: { type: string; status: FeedbackStatus; q?: string; offset?: number; limit?: number; list?: WritingList }) => {
    const qs = new URLSearchParams({ type: p.type, status: p.status, q: p.q ?? "",
                                     offset: String(p.offset ?? 0), limit: String(p.limit ?? 25),
                                     ...(p.list ? { list: p.list } : {}) });
    return getJson<{ total: number; items: FeedbackItem[]; names_to_fix_url?: string }>(`/api/feedback/items?${qs}`);
  },
  item: (id: number) => getJson<FeedbackItemDetail>(fbItem(id)),
  places: (id: number) => getJson<{ places: Record<string, PairPlace> }>(`${fbItem(id)}/places`),
  names: (id: number) => getJson<NameContext>(`${fbItem(id)}/names`),
  decide: (id: number, body: FeedbackDecisionBody) =>
    postJson<FeedbackItemDetail>(`${fbItem(id)}/decision`, body),
  reopen: (id: number) => postJson<FeedbackItemDetail>(`${fbItem(id)}/reopen`),
  orgPreview: (id: number, body: { decision: string; value?: string }) =>
    postJson<OrgPreview>(`${fbItem(id)}/org-preview`, body),
  sendAgain: (id: number) => postJson<FeedbackItemDetail>(`${fbItem(id)}/org-request`),
  /** "Show Vision's answer" on a masked item (409 on anything else). Recorded server-side: a
   *  decision made after it is kept out of the blind check. */
  reveal: (id: number) => postJson<Revealed>(`${fbItem(id)}/reveal`),
  refresh: (id: number) =>
    postJson<{ item: FeedbackItemDetail; refreshed: RefreshedRecord[] }>(`${fbItem(id)}/refresh`),
  photoReview: (p: PhotoReviewQuery & { min_flagged?: number }) =>
    getJson<PhotoReviewPage>(`/api/feedback/photo-review?${photoReviewQuery(p)}`),
  photoReviewDecide: (recordKey: string, body: PhotoReviewDecisionBody) =>
    postJson<PhotoReviewDecided>(
      `/api/feedback/photo-review/${encodeURIComponent(recordKey)}/decision`, body),
  /** The Summary view's page of flagged photos (at most 200). */
  photoReviewFlagged: (p: PhotoReviewQuery) =>
    getJson<FlaggedPage>(`/api/feedback/photo-review/flagged?${photoFlaggedQuery(p)}`),
  /** The rescoring audit loaded now (lib/photoAudit.ts). */
  photoReviewAudit: () => getJson<PhotoAuditInfo>("/api/feedback/photo-review/audit"),
  /** Keep / exclude decisions on photo items, written whole or not at all (a 400 says why).
   *  `keepalive`: sent as the page is hidden or left. */
  photoReviewBatch: (body: PhotoBatchBody, opts: { keepalive?: boolean } = {}) =>
    postJson<{ excluded: number; kept: number }>("/api/feedback/photo-review/batch", body, opts),
  recoveredLabels: (p: { tranche: string; status: FeedbackStatus; sort: string; q?: string; offset?: number;
                          limit?: number }) => {
    const qs = new URLSearchParams({ tranche: p.tranche, status: p.status, sort: p.sort, q: p.q ?? "",
                                     offset: String(p.offset ?? 0), limit: String(p.limit ?? 24) });
    return getJson<RecoveredPage>(`/api/feedback/recovered-labels?${qs}`);
  },
  /** Each photo's crops kept (an empty list rejects them all), written whole or not at all. */
  recoveredLabelsBatch: (decisions: { item_id: number; include: number[];
                                      boxes?: Record<string, [number, number, number, number]>; reason?: string }[]) =>
    postJson<{ saved: number; included: number; rejected: number }>("/api/feedback/recovered-labels/batch",
                                                                   { decisions }),
  photoViews: (p: { tab: string; status: FeedbackStatus; q?: string; offset?: number; limit?: number }) => {
    const qs = new URLSearchParams({ tab: p.tab, status: p.status, q: p.q ?? "",
                                     offset: String(p.offset ?? 0), limit: String(p.limit ?? 60) });
    return getJson<PhotoViewsPage>(`/api/feedback/photo-views?${qs}`);
  },
  /** A page of Photo views decisions, written whole or not at all (a 400 says why). */
  photoViewsBatch: (decisions: PhotoViewDecision[]) =>
    postJson<{ saved: number; unchanged: number; sent_to_exclusion_review: number }>(
      "/api/feedback/photo-views/batch", { decisions }),
  labelReview: (p: { status: FeedbackStatus; q?: string; offset?: number; limit?: number }) => {
    const qs = new URLSearchParams({ status: p.status, q: p.q ?? "", offset: String(p.offset ?? 0),
                                     limit: String(p.limit ?? 10) });
    return getJson<LabelReviewPage>(`/api/feedback/label-review?${qs}`);
  },
  labelReviewDecide: (itemId: number, body: LabelReviewDecisionBody) =>
    postJson<{ record: LabelReviewCard | null }>(
      `/api/feedback/label-review/${encodeURIComponent(String(itemId))}/decision`, body),
};

/** mycomap.org signs people in here; come back to the page they were on. */
export const signInUrl = () =>
  `/auth/signin?returnTo=${encodeURIComponent(location.pathname + location.search)}`;

export const api = {
  me: () => getJson<Me>("/api/me"),
  /** Where to go next: an open page, because a gated one would sign you straight back in. */
  async signOut(): Promise<string> {
    const res = await fetch("/auth/signout", { method: "POST" });
    rememberSignedIn(false);
    const body = await res.json().catch(() => ({}));
    return typeof body.next === "string" ? body.next : "/";
  },
  /** Answers given before the DNA verdict, scored once the record turned green (aggregates). */
  earlyAnswers: () => getJson<{ groups: EarlyAnswersGroup[]; sealed_after: string }>("/api/early-answers"),
  /** Held-out benchmark results imported on the server (aggregates only). */
  benchmarks: () => getJson<{ benchmarks: PublishedBenchmark[] }>("/api/benchmarks"),
  /** The experiment registry, for signed-in members only. */
  /** `skipped`: entries left out because they break the registry's rules (the server logs which). */
  experiments: () => getJson<{ experiments: ExperimentSummary[]; skipped?: number }>("/api/experiments"),
  experiment: (slug: string) => getJson<Experiment>(`/api/experiments/${encodeURIComponent(slug)}`),
  models: () => getJson<ModelsInfo>("/api/models"),
  stats: () => getJson<Stats>("/api/stats"),
  scoreboard: () => getJson<{ runs: ScoreRun[] }>("/api/scoreboard"),
  run: (id: number) => getJson<RunReport>(`/api/scoreboard/${id}`),
  howGood: () => getJson<HowGood>("/api/how-good"),
  /** The run the Identify page shows as its example result (MV_EXAMPLE_RUN), or none, with
   *  the run as its link shows anyone (`view`, null when it couldn't be read just then). */
  example: () => getJson<{ run: string | null; view?: RunView | null }>("/api/example"),
  speedDaily: () => getJson<{ days: SpeedDay[] }>("/api/speed/daily"),
  /** The v1 / v2 dropdowns: newer models' scores since their training cut. */
  dailyScores: () => getJson<DailyScores>("/api/daily-scores"),
  /** One photo sent as it is added, before Identify (earlyPhotos.ts): its token. */
  async photoAhead(photo: File, models: string[]): Promise<string> {
    const form = new FormData();
    form.append("photo", photo);
    form.append("models", models.join(","));
    const res = await fetch("/api/identify/photo", { method: "POST", body: form });
    if (!res.ok) throw new ApiError(res.status, await errorText(res));
    return ((await res.json()) as { token: string }).token;
  },
  /** A photo taken back out: the server forgets it now rather than in half an hour. */
  dropPhotoAhead(token: string): void {
    void fetch("/api/identify/photo/drop", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ token }), keepalive: true,
    }).catch(() => {});
  },
  /** `early`: the photos already on their way; they are named by token, and sent only when
   *  the server no longer holds them. `onWait(attempt, seconds)`: the server was busy and the
   *  photos wait in line.
   *  `onSent(fraction)`: how much of the photos has been sent, 0 to 1, for each try. */
  async identify(photos: File[], models: string[], where: Where = {},
                 onWait?: (attempt: number, seconds: number) => void,
                 onSent?: (fraction: number) => void, include: number[] = [], inatRef?: string,
                 early?: EarlyPhotos):
      Promise<{ results: IdentifyResult[]; context_used: ContextUsed; run?: RunRef; inat?: InatView }> {
    const form = new FormData();
    form.append("models", models.join(","));
    // "Include anyway": photos counted though their type would leave them out.
    if (include.length) form.append("include", include.join(","));
    if (where.lat?.trim() && where.lng?.trim()) {
      form.append("lat", where.lat.trim());
      form.append("lng", where.lng.trim());
    }
    if (where.observedOn) form.append("observed_on", where.observedOn);
    if (inatRef) form.append("inat_ref", inatRef);
    const post = (sent?: (fraction: number) => void) => sendWaitingInLine(
      () => postWithProgress("/api/identify", form, sent), onWait);
    const held = await early?.tokens(photos, onSent);
    if (held) {
      form.append("held", held.join(","));
      const res = await post();
      if (res.ok) return res.json();
      // 409: no longer held (a restart, half an hour). Anything else is the answer.
      if (res.status !== 409) throw new ApiError(res.status, await errorText(res));
      form.delete("held");
    }
    (early ? await early.copies(photos) : photos).forEach((p) => form.append("photos", p));
    const res = await post(onSent);
    if (!res.ok) throw new ApiError(res.status, await errorText(res));
    return res.json();
  },
  /** An iNat or MO observation's own photos, place and date, read by Vision: the answer
   *  kept from an earlier run (here, mycomap.org or the app) unless `rerun`. */
  async identifyObservation(source: "inat" | "mo", id: string, models: string[],
                            onWait?: (attempt: number, seconds: number) => void, rerun = false,
                            include: number[] = [], inatRef?: string):
      Promise<{ results: IdentifyResult[]; context_used: ContextUsed; observation: LinkedObservation;
                cached?: boolean; answered?: Answered; run?: RunRef; inat?: InatView }> {
    const res = await sendWaitingInLine(() => fetch("/api/identify/observation", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ source, id, models: models.join(","), ...(rerun ? { rerun: true } : {}),
                             ...(include.length ? { include } : {}), ...(inatRef ? { inat_ref: inatRef } : {}) }),
    }), onWait);
    if (!res.ok) throw new ApiError(res.status, await errorText(res));
    return res.json();
  },
};

/** A run's own link (runs.py), given with each answer on the site when run links are on. */
export interface RunRef { id: string; url: string }

/** A run as its link shows it (GET /api/runs/<id>): the answer as it was given, to anyone
 *  with the link. `mine`: the viewer ran it (their own part is then in `results`). */
export interface RunView {
  id: string;
  kind: "photos" | "observation";
  results: IdentifyResult[];
  context_used: ContextUsed;
  observation: LinkedObservation | null;
  /** UTC, ISO 8601. */
  answered_at: string;
  release: string | null;
  /** Photo copies kept (an upload); 0 for an observation, whose photos stay at its source. */
  photos: number;
  mine: boolean;
  can_delete: boolean;
  /** iNaturalist's suggestions, for the person who ran it only (inat_suggest.py). */
  inat?: InatView;
}

/** iNaturalist's suggestions while they are still on their way (inat_suggest.py). */
export const inatApi = {
  now: (ref: string, visionFailed = false) => getJson<{ inat: InatView | null }>(
    `/api/inat-suggestions/${encodeURIComponent(ref)}${visionFailed ? "?vision=failed" : ""}`),
};

/** "Where Vision looked" (looked.py): one photo's map of where its evidence for the answer's
 *  name was, on the centre square the model sees, and its match with a specimen photo. */
export interface LookedPhoto {
  /** Which of the run's photos (its index, as in per_photo). */
  photo: number;
  /** The square the model sees, as fractions of the photo. */
  crop: { x: number; y: number; w: number; h: number };
  /** Cells per side, and the map row by row, 0..255 (255: the strongest evidence). */
  grid: number;
  map: number[];
  /** Patches that look alike: [photo x, y, specimen x, y], fractions of each square. Shown
   *  only while the link still shows that specimen photo. */
  match: { pairs: number[][]; crop: LookedPhoto["crop"] | null;
           specimen: Pick<Specimen, "observation_id" | "name" | "similarity" | "photo_url"
                          | "photo_owner" | "record_url" | "source"> } | null;
}

export type LookedView =
  | { status: "ready"; name: string; made_at: string; photos: LookedPhoto[] }
  | { status: "working"; photos: number; done: number; ahead: number }
  | { status: "none" }
  | { status: "failed"; detail?: string };

/** The maps' state from a reply: 200 ready, 202 working, 404 none, 503 failed; any other
 *  status (401, 409, 429) is an ApiError the page words. */
async function lookedReply(res: Response): Promise<LookedView> {
  if (res.status === 200 || res.status === 202 || res.status === 503) return res.json();
  if (res.status === 404) {
    const body = await res.json().catch(() => null);
    if (body && body.status === "none") return { status: "none" };
  }
  throw new ApiError(res.status, await errorText(res));
}

export const lookedApi = {
  read: async (id: string) => lookedReply(await fetch(`/api/runs/${encodeURIComponent(id)}/looked`)),
  ask: async (id: string) => lookedReply(await fetch(`/api/runs/${encodeURIComponent(id)}/looked`, {
    method: "POST", credentials: "same-origin" })),
};

/** The context panel under a run's answer (find_context.py): mycomap.org's record numbers and,
 *  for the run's owner, the collection recommendation. null when off, nothing to show, or
 *  anything else: the panel is extra, never an error on the page. */
export const contextApi = {
  async read(id: string): Promise<FindContextView | null> {
    try {
      const res = await fetch(`/api/runs/${encodeURIComponent(id)}/context`, { credentials: "same-origin" });
      return res.status === 200 ? ((await res.json()) as FindContextView) : null;
    } catch {
      return null;
    }
  },
};

/** Where else on MycoMap the species a run answered with have a page (species_links.py): by
 *  species name. {} when off, unknown or anything else: the links are extra. */
export const elsewhereApi = {
  async read(id: string): Promise<Record<string, SpeciesPages>> {
    try {
      const res = await fetch(`/api/runs/${encodeURIComponent(id)}/elsewhere`, { credentials: "same-origin" });
      return res.status === 200 ? (((await res.json()) as { names?: Record<string, SpeciesPages> }).names ?? {}) : {};
    } catch {
      return {};
    }
  },
};

export const runApi = {
  open: (id: string) => getJson<RunView>(`/api/runs/${encodeURIComponent(id)}`),
  async remove(id: string): Promise<void> {
    const res = await fetch(`/api/runs/${encodeURIComponent(id)}`, { method: "DELETE" });
    if (!res.ok && res.status !== 404) throw new ApiError(res.status, await errorText(res));
  },
};

/** The observation a link pointed at (POST /api/identify/observation). */
export interface LinkedObservation {
  source: "inat" | "mo";
  id: string;
  url: string | null;
  /** Its photos at the source, and how many Vision read (the first ten it could). */
  photos: number;
  photos_used: number;
  name_at_source: string | null;
  rank_at_source: string | null;
  /** One per photo scored, in per_photo's order: its URL when the page may show it
   *  (Creative Commons or public domain), else null. */
  photos_shown: (string | null)[];
  /** It is one of Vision's DNA reference records, left out of its own answer. */
  excluded_reference: boolean;
  left_out_photos: number;
  /** Each scored photo's licence code and who took it, in photos_shown's order (kept runs). */
  photos_credit?: ({ licence: string | null; by: string | null } | null)[];
}

export const pct = (v: number | null | undefined, digits = 0) =>
  v == null ? "–" : `${(100 * v).toFixed(digits)}%`;

export const num = (v: number | null | undefined) => (v == null ? "–" : v.toLocaleString());

/** "backbone/method" key used by the API for one model. */
export const modelKey = (backbone: string, method: string) => `${backbone}/${method}`;

// --- Color the parts (color_parts_api.py; docs/color-the-parts.md) ----------------------------

/** A saved click: [x, y] (round 1), [x, y, label, size], [x, y, label, size, grow], or a
 *  drag: [x, y, label, size, grow, [[x, y], ...]]. x, y are 0-1 of the photo; label 1 include,
 *  0 exclude; size 0-2 = SAM's masks smallest first (null: SAM's top score); grow = Fill steps. */
export type PartClick = (number | null | [number, number][] | undefined)[];

export interface PartButton { code: string; label: string; color: string }

/** A group's button: the group's word for a part (a cup's "Outer surface" stores cap). */
export interface PartsGroupButton extends PartButton { what: string }

/** A group of fungi and its part buttons (Steve's "Mushroom parts by group" draft). */
export interface PartsGroup { code: string; label: string; buttons: PartsGroupButton[] }

export interface PartsGuess {
  grid: [number, number];
  /** One part code per patch, row by row (0 background). */
  labels: number[];
  /** The head's confidence per patch, 0-100. */
  conf: number[];
  found: { part: string; label: string; patches: number; sure: number }[];
  not_found: string[];
  /** The group the guess was read within: a part the group has no place for reads as its parent. */
  group?: string;
  model: string;
}

export interface PartsPhoto {
  photo_key: string;
  record_key: string;
  name: string;
  observation_url: string | null;
  image: string;
  width: number;
  height: number;
  /** The group whose buttons the photo starts with: its record's genus's, else "general". */
  group: string;
  genus: string;
  guess: PartsGuess;
  queue: PartsQueue;
}

export type PartsQueue = "mine" | "unsure";

export interface PartsCheckScore {
  checks: number; matched: number; total: number;
  score: number | null; weight: number | null; full: boolean;
}

export interface PartsMe { photos: number; missed_parts: number; check: PartsCheckScore }

/** The round being colored now, and the finished rounds that have a report. */
export interface PartsRoundNow { number: number; colored: number; people: number; target: number; reports: number[] }

/** "too few": under 8 photos or 15 marked spots, so the figures say nothing either way. */
export type PartsVerdict = "better" | "worse" | "same" | "too few";

/** Spots people marked that Vision names right, 0-1, before and after a retrain. */
export interface PartsScore { photos: number; squares: number; before: number | null; after: number | null; verdict: PartsVerdict }

export interface PartsReportRow extends PartsScore {
  part: string; label: string; color: string | null;
  /** Squares the detector calls this part, and the share that are. */
  called_before?: { squares: number; right: number | null };
  called_after?: { squares: number; right: number | null };
  /** The five-way check, over every usable photo of the round. */
  cross: PartsScore;
}

export interface PartsReportPicture {
  photo_key: string; record_key: string; name: string; image: string; observation_url: string | null;
  grid: [number, number]; spots: number; right_before: number; right_after: number;
  before: number[]; after: number[];
}

/** A finished round (color_parts_round.py). */
export interface PartsReport {
  set: string; set_label: string; round: number; made_at: string;
  /** Made from test data: the page says so above everything else. */
  test: boolean;
  colored: number; people: number; target: number;
  trust: { full: number; part: number; none: number };
  trained: { gold: number; round: number };
  scored: { gold: number; round: number; cross: number };
  overall: PartsScore & { cross: PartsScore };
  parts: PartsReportRow[];
  other_sets: (PartsScore & { set: string; label: string })[];
  pictures: PartsReportPicture[];
  fixes: { part: string; label: string; photos: number }[];
  you: null | { photos: number; fixes: { part: string; label: string; photos: number }[] };
  in_use: boolean;
  next: null | { part: string; label: string; why: "too few" | "lowest"; after?: number; marked_photos: number; scored_photos: number };
}

export interface PartsState {
  set: string;
  sets: { code: string; label: string; open: boolean; photos: number; check_photos: number }[];
  /** Every part's plain name and colour. */
  parts: PartButton[];
  groups: PartsGroup[];
  round: PartsRoundNow;
  queues: Record<PartsQueue, number>;
  me: PartsMe;
  sam: { installed: boolean; loaded: boolean; device: string };
  model: string;
}

export interface PartsRung { size: number | null; grow: number; area: number }

export interface PartsMask {
  png: string; width: number; height: number; area: number;
  ladder: { index: number; at: number; rungs: PartsRung[] };
}

export interface PartsCheckRow {
  part: string; label: string; result: "matched" | "partly" | "missed"; iou: number;
  instead: string | null; instead_label: string | null; tip: string | null;
}

export interface PartsSaved {
  saved: boolean;
  status: "done" | "accepted";
  missed_parts: string[];
  missed_labels: string[];
  check: null | { rows: PartsCheckRow[]; matched: number; total: number;
                  expert: Record<string, string>; yours: Record<string, string> };
  me: PartsMe;
}

export const colorPartsApi = {
  state: (set: string) => getJson<PartsState>(`/api/color-parts/state?set=${encodeURIComponent(set)}`),
  next: (set: string, queue: PartsQueue) =>
    getJson<{ photo: PartsPhoto | null; reason?: string }>(
      `/api/color-parts/next?set=${encodeURIComponent(set)}&queue=${queue}`),
  report: (set: string, round?: number) =>
    getJson<{ set: string; rounds: number[]; now: PartsRoundNow; report: PartsReport | null }>(
      `/api/color-parts/report?set=${encodeURIComponent(set)}${round == null ? "" : `&round=${round}`}`),
  warm: (photo_key: string) => postJson<{ ready: boolean; seconds: number }>("/api/color-parts/warm", { photo_key }),
  mask: (photo_key: string, clicks: PartClick[]) => postJson<PartsMask>("/api/color-parts/mask", { photo_key, clicks }),
  guess: (photo_key: string, group: string) =>
    getJson<{ guess: PartsGuess }>(`/api/color-parts/guess?photo_key=${encodeURIComponent(photo_key)}&group=${encodeURIComponent(group)}`),
  save: (body: { photo_key: string; clicks: Record<string, PartClick[]>; accepted: boolean; group: string; note?: string }) =>
    postJson<PartsSaved>("/api/color-parts/save", body),
  skip: (photo_key: string) => postJson<{ skipped: boolean }>("/api/color-parts/skip", { photo_key }),
};
