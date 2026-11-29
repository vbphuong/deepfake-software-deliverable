import Link from "next/link";
import { Card, SectionHeading, StatusBadge } from "@/components/ui";

const FEATURES = [
  {
    icon: (
      <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round">
        <circle cx="12" cy="12" r="10" />
        <path d="M12 6v6l4 2" />
      </svg>
    ),
    title: "Real-time analysis",
    desc: "Processes the first 30 s of any video in under 90 seconds on standard hardware.",
    color: "text-brand bg-brand/8",
  },
  {
    icon: (
      <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round">
        <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z" />
      </svg>
    ),
    title: "High accuracy",
    desc: "SSL+MIL model trained on HDTF and DigiFakeAV datasets with strong cross-dataset generalisation.",
    color: "text-emerald-600 bg-emerald-50",
  },
  {
    icon: (
      <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round">
        <rect x="2" y="3" width="20" height="14" rx="2" />
        <path d="M8 21h8M12 17v4" />
      </svg>
    ),
    title: "Multimodal signals",
    desc: "Fuses visual respiratory motion (shoulders) with acoustic speech signals for robust detection.",
    color: "text-purple-600 bg-purple-50",
  },
  {
    icon: (
      <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.75" strokeLinecap="round" strokeLinejoin="round">
        <path d="M20 7H4a2 2 0 00-2 2v6a2 2 0 002 2h16a2 2 0 002-2V9a2 2 0 00-2-2z" />
        <path d="M16 21V5a2 2 0 00-2-2h-4a2 2 0 00-2 2v16" />
      </svg>
    ),
    title: "Privacy-first",
    desc: "Videos are processed server-side and never stored permanently. Your data stays yours.",
    color: "text-amber-600 bg-amber-50",
  },
];

const STEPS = [
  {
    num: "01",
    title: "Upload or select a video",
    desc: "Drag and drop any MP4, MOV, or AVI file (up to 500 MB).",
  },
  {
    num: "02",
    title: "Model analysis",
    desc: "Our SSL+MIL model extracts respiratory-speech synchrony signals from audio and visuals.",
  },
  {
    num: "03",
    title: "Get detailed results",
    desc: "Receive a verdict with confidence score, raw signal metrics, and interpretation guide.",
  },
];

export default function HomePage() {
  return (
    <>
      {/* ── Hero ────────────────────────────────────────────── */}
      <section className="relative overflow-hidden bg-white border-b border-[#E2E8F0]">
        {/* Subtle grid background */}
        <div
          className="pointer-events-none absolute inset-0 opacity-[0.03]"
          style={{
            backgroundImage:
              "linear-gradient(#0F172A 1px, transparent 1px), linear-gradient(90deg, #0F172A 1px, transparent 1px)",
            backgroundSize: "40px 40px",
          }}
        />

        <div className="relative max-w-6xl mx-auto px-4 sm:px-6 py-20 lg:py-28">
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-12 items-center">
            {/* Left: Copy */}
            <div>
              <StatusBadge variant="neutral" size="sm">
                COS40006 Research Project
              </StatusBadge>

              <h1 className="mt-6 text-4xl sm:text-5xl font-extrabold tracking-tight text-content-heading leading-tight">
                Detect deepfakes{" "}
                <span className="text-brand">before they spread.</span>
              </h1>

              <p className="mt-5 text-lg text-content-muted leading-relaxed max-w-lg">
                DeepGuard analyses the respiratory-speech synchrony hidden in video — a signal no deepfake model replicates perfectly.
              </p>

              <div className="mt-8 flex flex-wrap gap-3">
                <Link href="/detect" className="btn-primary px-6 py-3 text-base">
                  Try it now
                  <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round">
                    <path d="M5 12h14M12 5l7 7-7 7" />
                  </svg>
                </Link>
                <Link href="/about" className="btn-secondary px-6 py-3 text-base">
                  Learn more
                </Link>
              </div>

              <p className="mt-5 text-xs text-content-muted">
                Supports MP4 · MOV · AVI · MKV · WebM — up to 500 MB
              </p>
            </div>

            {/* Right: Preview mockup */}
            <div className="relative">
              <div className="card p-5 shadow-card-hover">
                {/* Mock toolbar */}
                <div className="flex items-center gap-2 mb-4 pb-4 border-b border-[#E2E8F0]">
                  <div className="flex gap-1.5">
                    <span className="w-3 h-3 rounded-full bg-red-400" />
                    <span className="w-3 h-3 rounded-full bg-amber-400" />
                    <span className="w-3 h-3 rounded-full bg-green-400" />
                  </div>
                  <span className="text-xs text-content-muted ml-2 font-mono">deepguard / detection</span>
                </div>

                {/* Mock upload zone */}
                <div className="rounded-xl border-2 border-dashed border-[#E2E8F0] bg-surface-subtle p-8 text-center mb-4">
                  <div className="w-12 h-12 rounded-xl bg-brand/8 flex items-center justify-center mx-auto mb-3">
                    <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#2563EB" strokeWidth="1.75" strokeLinecap="round">
                      <path d="M21 15v4a2 2 0 01-2 2H5a2 2 0 01-2-2v-4" />
                      <polyline points="17 8 12 3 7 8" />
                      <line x1="12" y1="3" x2="12" y2="15" />
                    </svg>
                  </div>
                  <p className="text-sm font-medium text-content-heading">Drop video here</p>
                  <p className="text-xs text-content-muted mt-1">or click to browse</p>
                </div>

                {/* Mock result */}
                <div className="rounded-xl bg-status-real-bg border border-status-real-border p-4 flex items-center justify-between">
                  <div>
                    <p className="text-xs text-content-muted mb-0.5">Verdict</p>
                    <p className="text-lg font-bold text-status-real-text">REAL</p>
                  </div>
                  <div className="text-right">
                    <p className="text-xs text-content-muted mb-0.5">Confidence</p>
                    <p className="text-lg font-bold text-status-real-text font-mono">91.4%</p>
                  </div>
                  <div className="w-10 h-10 rounded-full bg-status-real-accent/20 flex items-center justify-center">
                    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#10B981" strokeWidth="2.5" strokeLinecap="round">
                      <path d="M20 6L9 17l-5-5" />
                    </svg>
                  </div>
                </div>
              </div>

              {/* Floating accent */}
              <div className="absolute -top-4 -right-4 w-20 h-20 rounded-2xl bg-brand/5 border border-brand/10 -z-10" />
              <div className="absolute -bottom-6 -left-6 w-28 h-28 rounded-2xl bg-emerald-50 border border-emerald-100 -z-10" />
            </div>
          </div>
        </div>
      </section>

      {/* ── Features ────────────────────────────────────────── */}
      <section className="py-20 bg-surface-subtle">
        <div className="max-w-6xl mx-auto px-4 sm:px-6">
          <SectionHeading
            eyebrow="Key highlights"
            title="Built for trust and accuracy"
            subtitle="Every design decision — from the model architecture to the UI — prioritises transparent, reliable results."
            center
          />

          <div className="mt-12 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-5">
            {FEATURES.map(({ icon, title, desc, color }) => (
              <Card key={title} hover className="p-6">
                <div className={["w-10 h-10 rounded-xl flex items-center justify-center mb-4", color].join(" ")}>
                  {icon}
                </div>
                <h3 className="text-sm font-semibold text-content-heading mb-2">
                  {title}
                </h3>
                <p className="text-xs text-content-muted leading-relaxed">
                  {desc}
                </p>
              </Card>
            ))}
          </div>
        </div>
      </section>

      {/* ── How it works ────────────────────────────────────── */}
      <section className="py-20 bg-white border-y border-[#E2E8F0]">
        <div className="max-w-6xl mx-auto px-4 sm:px-6">
          <SectionHeading
            eyebrow="Process"
            title="Three steps to a verdict"
            subtitle="Upload, analyse, interpret. It takes under two minutes."
          />

          <div className="mt-12 grid grid-cols-1 md:grid-cols-3 gap-8 relative">
            {/* Connector line (desktop only) */}
            <div className="hidden md:block absolute top-5 left-[16.67%] right-[16.67%] h-px bg-[#E2E8F0]" />

            {STEPS.map(({ num, title, desc }) => (
              <div key={num} className="relative flex flex-col gap-4">
                <div className="relative z-10 w-10 h-10 rounded-full bg-brand flex items-center justify-center">
                  <span className="text-xs font-bold text-white font-mono">{num}</span>
                </div>
                <div>
                  <h3 className="text-base font-semibold text-content-heading mb-1.5">
                    {title}
                  </h3>
                  <p className="text-sm text-content-muted leading-relaxed">{desc}</p>
                </div>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* ── Bottom CTA ──────────────────────────────────────── */}
      <section className="py-16 bg-surface-subtle">
        <div className="max-w-2xl mx-auto px-4 sm:px-6 text-center">
          <div className="card p-10 shadow-card-hover">
            <h2 className="text-2xl font-bold text-content-heading mb-3">
              Ready to verify a video?
            </h2>
            <p className="text-sm text-content-muted mb-6">
              No account required. Upload a video and get a result in seconds.
            </p>
            <Link href="/detect" className="btn-primary px-8 py-3 text-base justify-center">
              Open Detection Workspace
              <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round">
                <path d="M5 12h14M12 5l7 7-7 7" />
              </svg>
            </Link>
          </div>
        </div>
      </section>
    </>
  );
}
