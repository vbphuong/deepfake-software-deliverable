"use client";

import { useState } from "react";
import type { FormEvent } from "react";
import { Card, StatusBadge } from "@/components/ui";

const FAQ = [
  {
    q: "What video formats are supported?",
    a: "MP4, MOV, AVI, MKV, and WebM. Files up to 500 MB are accepted. Only the first 30 seconds are analysed.",
  },
  {
    q: "Is my video stored after analysis?",
    a: "No. Uploaded files are processed in memory and discarded immediately after the result is returned. We do not store or log any video content.",
  },
  {
    q: "How accurate is the model?",
    a: "Performance varies by dataset and compression. We're actively evaluating on HDTF and DigiFakeAV benchmarks — check the About page for the latest reported metrics.",
  },
  {
    q: "Can I use this for legal evidence?",
    a: "DeepGuard is a research prototype and should not be used as sole legal evidence. It is designed to assist human review, not replace forensic analysis.",
  },
];

type ToastState = "idle" | "sending" | "success" | "error";

export default function ContactPage() {
  const [openFaq, setOpenFaq] = useState<number | null>(null);
  const [toast, setToast] = useState<ToastState>("idle");
  const [form, setForm] = useState({
    name: "",
    email: "",
    subject: "",
    message: "",
  });
  const [errors, setErrors] = useState<Partial<typeof form>>({});

  const validate = () => {
    const e: Partial<typeof form> = {};
    if (!form.name.trim()) e.name = "Name is required.";
    if (!form.email.trim()) e.email = "Email is required.";
    else if (!/\S+@\S+\.\S+/.test(form.email)) e.email = "Enter a valid email.";
    if (!form.subject.trim()) e.subject = "Subject is required.";
    if (!form.message.trim()) e.message = "Message is required.";
    return e;
  };

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    const errs = validate();
    if (Object.keys(errs).length > 0) {
      setErrors(errs);
      return;
    }
    setErrors({});
    setToast("sending");

    // Simulate submission (replace with real endpoint)
    await new Promise((r) => setTimeout(r, 1200));
    setToast("success");
    setForm({ name: "", email: "", subject: "", message: "" });
    setTimeout(() => setToast("idle"), 5000);
  };

  const field = (
    id: keyof typeof form,
    label: string,
    type: "input" | "textarea" = "input"
  ) => (
    <div>
      <label htmlFor={id} className="block text-xs font-semibold text-content-body mb-1.5">
        {label}
      </label>
      {type === "textarea" ? (
        <textarea
          id={id}
          rows={5}
          value={form[id]}
          onChange={(e) => setForm((f) => ({ ...f, [id]: e.target.value }))}
          className={[
            "input resize-none",
            errors[id] ? "border-status-fake-accent focus:ring-status-fake-accent/20" : "",
          ].join(" ")}
          placeholder={`Your ${label.toLowerCase()}…`}
        />
      ) : (
        <input
          id={id}
          type={id === "email" ? "email" : "text"}
          value={form[id]}
          onChange={(e) => setForm((f) => ({ ...f, [id]: e.target.value }))}
          className={[
            "input",
            errors[id] ? "border-status-fake-accent focus:ring-status-fake-accent/20" : "",
          ].join(" ")}
          placeholder={`Your ${label.toLowerCase()}…`}
        />
      )}
      {errors[id] && (
        <p className="mt-1 text-xs text-status-fake-accent">{errors[id]}</p>
      )}
    </div>
  );

  return (
    <div className="max-w-6xl mx-auto px-4 sm:px-6 py-16">
      {/* Header */}
      <div className="mb-12">
        <StatusBadge variant="neutral" size="sm">Get in touch</StatusBadge>
        <h1 className="mt-4 text-4xl font-extrabold tracking-tight text-content-heading">
          Contact us
        </h1>
        <p className="mt-3 text-base text-content-muted max-w-xl">
          Have a question, bug report, or collaboration idea? Reach out via the form or directly.
        </p>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-5 gap-10">
        {/* Left: Info + FAQ */}
        <div className="md:col-span-2 flex flex-col gap-8">
          {/* Contact info */}
          <Card className="p-6">
            <h2 className="text-sm font-semibold text-content-heading mb-5">Direct contact</h2>
            <ul className="space-y-4">
              <li className="flex items-center gap-3 text-sm text-content-muted">
                <div className="w-8 h-8 rounded-lg bg-brand/8 flex items-center justify-center shrink-0">
                  <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#2563EB" strokeWidth="2" strokeLinecap="round">
                    <path d="M4 4h16c1.1 0 2 .9 2 2v12c0 1.1-.9 2-2 2H4c-1.1 0-2-.9-2-2V6c0-1.1.9-2 2-2z" />
                    <polyline points="22,6 12,13 2,6" />
                  </svg>
                </div>
                <a href="mailto:105710430@student.swin.edu.au" className="hover:text-content-heading transition-colors">
                  105710430@student.swin.edu.au
                </a>
              </li>
              <li className="flex items-center gap-3 text-sm text-content-muted">
                <div className="w-8 h-8 rounded-lg bg-brand/8 flex items-center justify-center shrink-0">
                  <svg width="15" height="15" viewBox="0 0 24 24" fill="#2563EB">
                    <path d="M12 2C6.477 2 2 6.484 2 12.017c0 4.425 2.865 8.18 6.839 9.504.5.092.682-.217.682-.483 0-.237-.008-.868-.013-1.703-2.782.605-3.369-1.343-3.369-1.343-.454-1.158-1.11-1.466-1.11-1.466-.908-.62.069-.608.069-.608 1.003.07 1.531 1.032 1.531 1.032.892 1.53 2.341 1.088 2.91.832.092-.647.35-1.088.636-1.338-2.22-.253-4.555-1.113-4.555-4.951 0-1.093.39-1.988 1.029-2.688-.103-.253-.446-1.272.098-2.65 0 0 .84-.27 2.75 1.026A9.564 9.564 0 0112 6.844c.85.004 1.705.115 2.504.337 1.909-1.296 2.747-1.027 2.747-1.027.546 1.379.202 2.398.1 2.651.64.7 1.028 1.595 1.028 2.688 0 3.848-2.339 4.695-4.566 4.943.359.309.678.92.678 1.855 0 1.338-.012 2.419-.012 2.747 0 .268.18.58.688.482A10.019 10.019 0 0022 12.017C22 6.484 17.522 2 12 2z" />
                  </svg>
                </div>
                <a href="https://github.com/vbphuong" target="_blank" rel="noopener noreferrer" className="hover:text-content-heading transition-colors">
                  github.com/vbphuong
                </a>
              </li>
              <li className="flex items-center gap-3 text-sm text-content-muted">
                <div className="w-8 h-8 rounded-lg bg-brand/8 flex items-center justify-center shrink-0">
                  <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#2563EB" strokeWidth="2" strokeLinecap="round">
                    <path d="M21 10c0 7-9 13-9 13s-9-6-9-13a9 9 0 0118 0z" />
                    <circle cx="12" cy="10" r="3" />
                  </svg>
                </div>
                Swinburne University of Technology, Melbourne
              </li>
            </ul>
          </Card>

          {/* FAQ accordion */}
          <Card className="p-6">
            <h2 className="text-sm font-semibold text-content-heading mb-4">FAQ</h2>
            <ul className="space-y-2">
              {FAQ.map((item, i) => (
                <li key={i} className="border-b border-[#F1F5F9] last:border-0">
                  <button
                    className="w-full text-left py-3 flex items-start justify-between gap-3 group"
                    onClick={() => setOpenFaq(openFaq === i ? null : i)}
                    aria-expanded={openFaq === i}
                  >
                    <span className="text-sm font-medium text-content-heading group-hover:text-brand transition-colors">
                      {item.q}
                    </span>
                    <svg
                      width="16"
                      height="16"
                      viewBox="0 0 24 24"
                      fill="none"
                      stroke="currentColor"
                      strokeWidth="2"
                      strokeLinecap="round"
                      className={[
                        "shrink-0 text-content-muted mt-0.5 transition-transform duration-200",
                        openFaq === i ? "rotate-180" : "",
                      ].join(" ")}
                    >
                      <path d="M6 9l6 6 6-6" />
                    </svg>
                  </button>
                  {openFaq === i && (
                    <p className="pb-3 text-xs text-content-muted leading-relaxed animate-fade-in">
                      {item.a}
                    </p>
                  )}
                </li>
              ))}
            </ul>
          </Card>
        </div>

        {/* Right: Contact form */}
        <div className="md:col-span-3">
          <Card className="p-8">
            <h2 className="text-sm font-semibold text-content-heading mb-6">Send a message</h2>

            {/* Toast */}
            {toast === "success" && (
              <div className="mb-5 flex items-center gap-3 p-4 rounded-xl bg-status-real-bg border border-status-real-border animate-slide-up">
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#10B981" strokeWidth="2.5" strokeLinecap="round">
                  <path d="M20 6L9 17l-5-5" />
                </svg>
                <p className="text-sm text-status-real-text font-medium">
                  Message sent! We&apos;ll get back to you soon.
                </p>
              </div>
            )}

            <form onSubmit={handleSubmit} className="space-y-5" noValidate>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-5">
                {field("name", "Full name")}
                {field("email", "Email address")}
              </div>
              {field("subject", "Subject")}
              {field("message", "Message", "textarea")}

              <button
                type="submit"
                disabled={toast === "sending"}
                className="btn-primary w-full justify-center py-3 disabled:opacity-60 disabled:cursor-not-allowed"
              >
                {toast === "sending" ? (
                  <>
                    <svg className="animate-spin h-4 w-4" viewBox="0 0 24 24" fill="none">
                      <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
                      <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8v4a4 4 0 00-4 4H4z" />
                    </svg>
                    Sending…
                  </>
                ) : (
                  "Send message"
                )}
              </button>
            </form>
          </Card>
        </div>
      </div>
    </div>
  );
}
