import { useEffect } from "react";
import { WHERE_IT_FITS_TITLE } from "@/lib/whereItFits";
import { WhereItFits } from "./whereItFits/Body";
import att222661230 from "./whereItFits/att-222661230.jpg";
import att23872818 from "./whereItFits/att-23872818.jpg";
import att554818809 from "./whereItFits/att-554818809.jpg";
import featLaccaria from "./whereItFits/feat-laccaria.jpg";
import featAmanita from "./whereItFits/feat-amanita.jpg";
import featDaedaleopsis from "./whereItFits/feat-daedaleopsis.jpg";
import featBoletus from "./whereItFits/feat-boletus.jpg";
import featLycoperdon from "./whereItFits/feat-lycoperdon.jpg";

// Built files land under /assets/, which signed-out visitors can load (signin.PUBLIC_FILE_DIRS).
const URLS: Record<string, string> = {
  "att-222661230.jpg": att222661230,
  "att-23872818.jpg": att23872818,
  "att-554818809.jpg": att554818809,
  "feat-laccaria.jpg": featLaccaria,
  "feat-amanita.jpg": featAmanita,
  "feat-daedaleopsis.jpg": featDaedaleopsis,
  "feat-boletus.jpg": featBoletus,
  "feat-lycoperdon.jpg": featLycoperdon,
};

/** Where Vision fits: the page with its built image addresses (Body takes them as a prop, so
 *  tests render it without a bundler). */
export function WhereItFitsPage() {
  useEffect(() => {
    const before = document.title;
    document.title = WHERE_IT_FITS_TITLE;
    return () => { document.title = before; };
  }, []);
  return <WhereItFits urls={URLS} />;
}
