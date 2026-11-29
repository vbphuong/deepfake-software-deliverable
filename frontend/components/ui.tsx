import { ReactNode } from "react";

type Variant = "real" | "fake" | "warn" | "neutral";

const VARIANT_STYLES: Record<Variant, string> = {
  real: "bg-status-real-bg border-status-real-border text-status-real-text",
  fake: "bg-status-fake-bg border-status-fake-border text-status-fake-text",
  warn: "bg-status-warn-bg border-status-warn-border text-status-warn-text",
  neutral: "bg-slate-100 border-slate-200 text-slate-600",
};

const DOT_STYLES: Record<Variant, string> = {
  real: "bg-status-real-accent",
  fake: "bg-status-fake-accent",
  warn: "bg-status-warn-accent",
  neutral: "bg-slate-400",
};

interface StatusBadgeProps {
  variant: Variant;
  children: ReactNode;
  showDot?: boolean;
  size?: "sm" | "md" | "lg";
}

export function StatusBadge({
  variant,
  children,
  showDot = true,
  size = "md",
}: StatusBadgeProps) {
  const sizeClass =
    size === "sm"
      ? "px-2 py-0.5 text-xs"
      : size === "lg"
      ? "px-4 py-1.5 text-base"
      : "px-3 py-1 text-sm";

  return (
    <span
      className={[
        "inline-flex items-center gap-1.5 rounded-full border font-semibold",
        sizeClass,
        VARIANT_STYLES[variant],
      ].join(" ")}
    >
      {showDot && (
        <span
          className={["w-1.5 h-1.5 rounded-full shrink-0", DOT_STYLES[variant]].join(" ")}
        />
      )}
      {children}
    </span>
  );
}

/* ─── Generic card wrapper ─────────────────────────────────────────── */
interface CardProps {
  children: ReactNode;
  className?: string;
  hover?: boolean;
}

export function Card({ children, className = "", hover = false }: CardProps) {
  return (
    <div
      className={[
        "card",
        hover ? "hover:shadow-card-hover transition-shadow duration-200" : "",
        className,
      ].join(" ")}
    >
      {children}
    </div>
  );
}

/* ─── Section heading ──────────────────────────────────────────────── */
interface SectionHeadingProps {
  eyebrow?: string;
  title: string;
  subtitle?: string;
  center?: boolean;
}

export function SectionHeading({
  eyebrow,
  title,
  subtitle,
  center = false,
}: SectionHeadingProps) {
  const align = center ? "text-center mx-auto" : "";
  return (
    <div className={["max-w-2xl", align].join(" ")}>
      {eyebrow && (
        <p className="section-label mb-3">{eyebrow}</p>
      )}
      <h2 className="text-3xl font-bold tracking-tight text-content-heading">
        {title}
      </h2>
      {subtitle && (
        <p className="mt-3 text-base text-content-muted leading-relaxed">
          {subtitle}
        </p>
      )}
    </div>
  );
}
