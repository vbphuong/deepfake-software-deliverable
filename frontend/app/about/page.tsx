import type { Metadata } from "next";
import { Card, SectionHeading, StatusBadge } from "@/components/ui";

export const metadata: Metadata = {
  title: "About",
  description: "Learn about DeepGuard's architecture, model pipeline, and the team behind it.",
};

const PIPELINE_STEPS = [
  {
    step: "1",
    title: "Pre-processing",
    desc: "Video is decoded and segmented into 10-second windows. Audio is resampled to 16 kHz; shoulder ROI is extracted at 10 Hz.",
    color: "bg-brand/8 text-brand border-brand/20",
  },
  {
    step: "2",
    title: "Feature extraction (SSL)",
    desc: "A self-supervised WavLM encoder extracts acoustic representations. A PoseNet-derived model extracts respiratory motion features.",
    color: "bg-purple-50 text-purple-600 border-purple-200",
  },
  {
    step: "3",
    title: "Synchrony scoring",
    desc: "Cross-modal coupling between audio and visual respiratory signals is computed per segment using mutual-information-based metrics.",
    color: "bg-amber-50 text-amber-600 border-amber-200",
  },
  {
    step: "4",
    title: "MIL aggregation & prediction",
    desc: "A Multiple-Instance Learning (MIL) head aggregates segment-level scores into a single video-level REAL / DEEPFAKE prediction.",
    color: "bg-emerald-50 text-emerald-600 border-emerald-200",
  },
];

const METRICS = [
  { label: "AUROC (DigiFakeAV)", value: "—", note: "placeholder" },
  { label: "AUROC (HDTF)", value: "—", note: "placeholder" },
  { label: "Avg inference time", value: "~60 s", note: "30 s video · CPU" },
  { label: "Segments per video", value: "3–10", note: "10 s windows" },
];

const TECH = [
  "PyTorch", "WavLM (SSL)", "FastAPI", "Next.js 14",
  "Tailwind CSS", "TypeScript", "HDTF dataset", "DigiFakeAV dataset",
];

const TEAM = [
  {
    name: "Team Member A",
    role: "Model Architecture & Training",
    github: "https://github.com/",
  },
  {
    name: "Team Member B",
    role: "Signal Processing & Feature Engineering",
    github: "https://github.com/",
  },
  {
    name: "Team Member C",
    role: "Frontend & API Integration",
    github: "https://github.com/",
  },
];

export default function AboutPage() {
  return (
    <div className="max-w-6xl mx-auto px-4 sm:px-6 py-16">
      {/* Header */}
      <div className="mb-14">
        <StatusBadge variant="neutral" size="sm">About the project</StatusBadge>
        <h1 className="mt-4 text-4xl font-extrabold tracking-tight text-content-heading">
          How DeepGuard works
        </h1>
        <p className="mt-4 text-lg text-content-muted max-w-2xl leading-relaxed">
          DeepGuard is a research prototype developed at Swinburne University (COS40006) that exploits the physiological link between breathing and speech — a signal that generative face-swap models cannot fabricate.
        </p>
      </div>

      {/* Background */}
      <section className="mb-16">
        <SectionHeading eyebrow="Context" title="The problem we solve" />
        <div className="mt-6 grid grid-cols-1 md:grid-cols-2 gap-6">
          <Card className="p-6">
            <h3 className="text-sm font-semibold text-content-heading mb-2">Why existing detectors fail</h3>
            <p className="text-sm text-content-muted leading-relaxed">
              Most deepfake detectors rely on pixel-level artefacts that disappear as generation quality improves. They generalise poorly to unseen generative models and compression levels.
            </p>
          </Card>
          <Card className="p-6">
            <h3 className="text-sm font-semibold text-content-heading mb-2">Our biometric approach</h3>
            <p className="text-sm text-content-muted leading-relaxed">
              Real speakers involuntarily synchronise shoulder motion with their breathing rhythm. This coupling is absent in synthesised video — giving us a robust, model-agnostic signal.
            </p>
          </Card>
        </div>
      </section>

      {/* Pipeline */}
      <section className="mb-16">
        <SectionHeading eyebrow="Architecture" title="Detection pipeline" />
        <div className="mt-8 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-5">
          {PIPELINE_STEPS.map(({ step, title, desc, color }) => (
            <Card key={step} className="p-5">
              <div className={["w-9 h-9 rounded-lg border flex items-center justify-center text-xs font-bold font-mono mb-4", color].join(" ")}>
                {step}
              </div>
              <h3 className="text-sm font-semibold text-content-heading mb-2">{title}</h3>
              <p className="text-xs text-content-muted leading-relaxed">{desc}</p>
            </Card>
          ))}
        </div>
      </section>

      {/* Metrics + Tech */}
      <section className="mb-16 grid grid-cols-1 md:grid-cols-2 gap-8">
        {/* Metrics */}
        <div>
          <SectionHeading eyebrow="Performance" title="Model metrics" />
          <div className="mt-6 card divide-y divide-[#F1F5F9]">
            {METRICS.map(({ label, value, note }) => (
              <div key={label} className="flex items-center justify-between px-5 py-3.5">
                <div>
                  <p className="text-sm font-medium text-content-heading">{label}</p>
                  <p className="text-xs text-content-muted">{note}</p>
                </div>
                <span className="font-mono text-sm font-semibold text-content-heading">
                  {value}
                </span>
              </div>
            ))}
          </div>
        </div>

        {/* Tech stack */}
        <div>
          <SectionHeading eyebrow="Stack" title="Technologies used" />
          <div className="mt-6 flex flex-wrap gap-2">
            {TECH.map((t) => (
              <span
                key={t}
                className="px-3 py-1.5 rounded-lg text-xs font-medium bg-white border border-[#E2E8F0] text-content-body shadow-sm"
              >
                {t}
              </span>
            ))}
          </div>
        </div>
      </section>

      {/* Team */}
      <section>
        <SectionHeading eyebrow="Team" title="Meet the researchers" />
        <div className="mt-8 grid grid-cols-1 sm:grid-cols-3 gap-5">
          {TEAM.map(({ name, role, github }) => (
            <Card key={name} hover className="p-5">
              <div className="w-10 h-10 rounded-full bg-brand/8 flex items-center justify-center mb-3">
                <span className="text-brand font-bold text-sm">
                  {name.split(" ").map((w) => w[0]).join("")}
                </span>
              </div>
              <p className="text-sm font-semibold text-content-heading">{name}</p>
              <p className="text-xs text-content-muted mt-0.5">{role}</p>
              <a
                href={github}
                target="_blank"
                rel="noopener noreferrer"
                className="mt-3 inline-flex items-center gap-1.5 text-xs text-content-muted hover:text-content-heading transition-colors"
              >
                <svg width="13" height="13" viewBox="0 0 24 24" fill="currentColor">
                  <path d="M12 2C6.477 2 2 6.484 2 12.017c0 4.425 2.865 8.18 6.839 9.504.5.092.682-.217.682-.483 0-.237-.008-.868-.013-1.703-2.782.605-3.369-1.343-3.369-1.343-.454-1.158-1.11-1.466-1.11-1.466-.908-.62.069-.608.069-.608 1.003.07 1.531 1.032 1.531 1.032.892 1.53 2.341 1.088 2.91.832.092-.647.35-1.088.636-1.338-2.22-.253-4.555-1.113-4.555-4.951 0-1.093.39-1.988 1.029-2.688-.103-.253-.446-1.272.098-2.65 0 0 .84-.27 2.75 1.026A9.564 9.564 0 0112 6.844c.85.004 1.705.115 2.504.337 1.909-1.296 2.747-1.027 2.747-1.027.546 1.379.202 2.398.1 2.651.64.7 1.028 1.595 1.028 2.688 0 3.848-2.339 4.695-4.566 4.943.359.309.678.92.678 1.855 0 1.338-.012 2.419-.012 2.747 0 .268.18.58.688.482A10.019 10.019 0 0022 12.017C22 6.484 17.522 2 12 2z" />
                </svg>
                GitHub
              </a>
            </Card>
          ))}
        </div>
      </section>
    </div>
  );
}
