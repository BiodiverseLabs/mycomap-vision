import { Component, lazy, Suspense, useEffect, type ReactNode } from "react";
import { useQuery } from "@tanstack/react-query";
import { Redirect, Route, Switch, useLocation } from "wouter";
import { Layout, PageHeader } from "@/components/Layout";
import { IdentifyPage } from "@/pages/Identify";
import { RunPage } from "@/pages/Run";
import { liveRuns } from "@/lib/runLink";
import { api, signInUrl } from "@/lib/api";
import { API_PATH, MOVED, mustSignIn } from "@/lib/research";
import { isLoadError, rememberSignedIn, signedInBefore } from "@/lib/visitor";
import { FEEDBACK_PATH } from "@/lib/feedback";
import { CHECK_LIST_PATH } from "@/lib/checkList";
import { WHERE_IT_FITS_PATH } from "@/lib/whereItFits";

// Every page but Identify and a run's own loads when it is opened, so someone with photos to
// identify doesn't wait for the Research and Human Feedback code (Steve, 2026-12-16).
const CheckListPage = lazy(() => import("@/pages/CheckList").then((m) => ({ default: m.CheckListPage })));
const ResultsPage = lazy(() => import("@/pages/Results").then((m) => ({ default: m.ResultsPage })));
const DataPage = lazy(() => import("@/pages/Data").then((m) => ({ default: m.DataPage })));
const AboutPage = lazy(() => import("@/pages/About").then((m) => ({ default: m.AboutPage })));
const WhereItFitsPage = lazy(() => import("@/pages/WhereItFits").then((m) => ({ default: m.WhereItFitsPage })));
const GetInvolvedPage = lazy(() => import("@/pages/GetInvolved").then((m) => ({ default: m.GetInvolvedPage })));
const ApiDocsPage = lazy(() => import("@/pages/ApiDocs").then((m) => ({ default: m.ApiDocsPage })));
const ResearchPage = lazy(() => import("@/pages/ResearchLanding").then((m) => ({ default: m.ResearchPage })));
const BenchmarkPage = lazy(() => import("@/pages/Benchmarks").then((m) => ({ default: m.BenchmarkPage })));
const BenchmarksPage = lazy(() => import("@/pages/Benchmarks").then((m) => ({ default: m.BenchmarksPage })));
const ProtocolsPage = lazy(() => import("@/pages/Protocols").then((m) => ({ default: m.ProtocolsPage })));
const ForResearchersPage = lazy(() => import("@/pages/ForResearchers").then((m) => ({ default: m.ForResearchersPage })));
const ExcludedPhotosPage = lazy(() => import("@/pages/ExcludedPhotos").then((m) => ({ default: m.ExcludedPhotosPage })));
const ExperimentPage = lazy(() => import("@/pages/Experiments").then((m) => ({ default: m.ExperimentPage })));
const ExperimentsPage = lazy(() => import("@/pages/Experiments").then((m) => ({ default: m.ExperimentsPage })));
const FeedbackPage = lazy(() => import("@/pages/Feedback").then((m) => ({ default: m.FeedbackPage })));

/** A page's code that can't be fetched: the site was updated while this tab was open (the old
 *  files are gone), or the connection dropped. Reloading gets the current site. */
class PageLoad extends Component<{ path: string; children: ReactNode }, { error: unknown }> {
  state = { error: null as unknown };
  static getDerivedStateFromError(error: unknown) {
    return { error };
  }
  // Moving on to another page tries again. Never by a `key`: Identify's address changes to
  // the run's own link as its answer arrives, and a new key would throw the answer away.
  componentDidUpdate(before: { path: string }) {
    if (before.path !== this.props.path && this.state.error) this.setState({ error: null });
  }
  render() {
    if (!this.state.error) return this.props.children;
    if (!isLoadError(this.state.error)) throw this.state.error;
    return (
      <div className="container mx-auto space-y-3 px-4 py-16 text-center text-[#5c4a3a]" data-testid="page-load-failed">
        <p>This page couldn't load. MycoMap Vision may have just been updated.</p>
        <button type="button" className="font-semibold text-[#4f7a43] underline" onClick={() => window.location.reload()}>
          Reload the page
        </button>
      </div>
    );
  }
}

const PageLoading = () => (
  <div className="flex min-h-[60vh] items-center justify-center text-muted-foreground" role="status">Loading…</div>
);

export function App() {
  const [location] = useLocation();
  const me = useQuery({ queryKey: ["me"], queryFn: api.me, retry: false });
  const signedIn = !!me.data?.user;
  useEffect(() => { if (signedIn) rememberSignedIn(true); }, [signedIn]);
  // A signed-out visitor who moves on to a members' page signs in first, as a full page load
  // would make them (signin.PUBLIC_PAGES). Identify itself is open to look at.
  if (mustSignIn(me.data, location, window.location.search, signedInBefore())) {
    window.location.assign(signInUrl());
    return null;
  }
  return (
    <Layout>
      <PageLoad path={location}>
      <Suspense fallback={<PageLoading />}>
      <Switch>
        <Route path="/" component={IdentifyPage} />
        {/* A run's own link (lib/runLink.ts). The tab that just ran it stays on Identify. */}
        <Route path="/r/:id">{(params) => liveRuns.has(params.id) ? <IdentifyPage /> : <RunPage id={params.id} />}</Route>
        <Route path={CHECK_LIST_PATH} component={CheckListPage} />
        <Route path="/about" component={AboutPage} />
        <Route path={WHERE_IT_FITS_PATH} component={WhereItFitsPage} />
        <Route path="/get-involved" component={GetInvolvedPage} />
        <Route path="/research" component={ResearchPage} />
        <Route path="/research/results" component={ResultsPage} />
        <Route path="/research/benchmarks" component={BenchmarksPage} />
        <Route path="/research/benchmarks/:slug">
          {(params) => <BenchmarkPage slug={params.slug} />}
        </Route>
        <Route path="/research/protocols" component={ProtocolsPage} />
        <Route path="/research/data" component={DataPage} />
        <Route path="/research/experiments" component={ExperimentsPage} />
        <Route path="/research/experiments/:slug">
          {(params) => <ExperimentPage slug={params.slug} />}
        </Route>
        <Route path="/research/for-researchers" component={ForResearchersPage} />
        <Route path="/research/excluded-photos" component={ExcludedPhotosPage} />
        <Route path={API_PATH} component={ApiDocsPage} />
        <Route path={FEEDBACK_PATH} component={FeedbackPage} />
        {Object.entries(MOVED).map(([from, to]) => (
          <Route key={from} path={from}><Redirect to={to} replace /></Route>
        ))}
        <Route>
          <PageHeader title="Page not found" />
        </Route>
      </Switch>
      </Suspense>
      </PageLoad>
    </Layout>
  );
}
