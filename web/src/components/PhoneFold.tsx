// On a phone, a section of the result folded to one line until it is tapped (Steve,
// 2026-12-16): the answer, the second opinion, the recommendation and the closest specimens
// stay open. Wider screens show every section as before.
import { useSyncExternalStore, useState, type ReactNode } from "react";
import { ChevronRight } from "lucide-react";

const PHONE = "(max-width: 639px)";

// One reader for the page and for a render to text (its tests).
const onPhone = () => globalThis.matchMedia?.(PHONE).matches ?? false;

export function usePhone(): boolean {
  return useSyncExternalStore(
    (changed) => {
      const m = window.matchMedia?.(PHONE);
      m?.addEventListener("change", changed);
      return () => m?.removeEventListener("change", changed);
    },
    onPhone,
    onPhone,
  );
}

export const FOLD_ROW = "flex min-h-11 w-full items-center justify-between gap-3 rounded-md border border-[#A87146]/20 px-3 py-2 text-left text-sm font-medium text-[#4a3728] hover:bg-[#faf9f7]";

export function PhoneFold({ title, children, testId }: { title: string; children: ReactNode; testId: string }) {
  const phone = usePhone();
  const [open, setOpen] = useState(false);
  if (!phone) return <>{children}</>;
  return (
    <div data-testid={testId}>
      <button type="button" className={FOLD_ROW} aria-expanded={open} onClick={() => setOpen(!open)}>
        <span>{title}</span>
        <ChevronRight className={`h-4 w-4 shrink-0 transition-transform ${open ? "rotate-90" : ""}`} aria-hidden />
      </button>
      {open && <div className="pt-3">{children}</div>}
    </div>
  );
}
