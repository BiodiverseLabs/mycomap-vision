import { useEffect, useMemo } from "react";
import html from "./whereItFits/page.html?raw";
import "./whereItFits/page.css";
import { WHERE_IT_FITS_TITLE, withImageUrls } from "@/lib/whereItFits";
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

/** Where Vision fits. The page is a fixed fragment written for it (no outside or user text),
 *  so it is set as HTML; lib/whereItFits.test.ts checks what it may carry. */
export function WhereItFitsPage() {
  const page = useMemo(() => withImageUrls(html, URLS), []);
  useEffect(() => {
    const before = document.title;
    document.title = WHERE_IT_FITS_TITLE;
    return () => { document.title = before; };
  }, []);
  return <div className="wvf" dangerouslySetInnerHTML={{ __html: page }} />;
}
