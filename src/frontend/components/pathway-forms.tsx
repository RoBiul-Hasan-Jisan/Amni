"use client";
import * as React from "react";
import { useRouter } from "next/navigation";
import { Button } from "@/frontend/components/ui/button";

async function post(url: string, body: unknown) {
  const res = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  return { ok: res.ok, data: await res.json().catch(() => ({})) };
}

export function ProjectForm({ id, rubric, url: saved }: { id: string; rubric: string[]; url?: string }) {
  const [url, setUrl] = React.useState(saved ?? "");
  const [checks, setChecks] = React.useState<number[]>([]);
  const [msg, setMsg] = React.useState("");
  const router = useRouter();
  return (
    <div className="space-y-2">
      {rubric.map((r, i) => (
        <label key={r} className="flex gap-2">
          <input type="checkbox" checked={checks.includes(i)} onChange={() => setChecks((c) => (c.includes(i) ? c.filter((x) => x !== i) : [...c, i]))} />{r}
        </label>
      ))}
      <input aria-label="Project link" className="w-full rounded-xl border-2 border-border bg-background p-2" placeholder="https://github.com/you/project" value={url} onChange={(e) => setUrl(e.target.value)} />
      <Button onClick={async () => { const r = await post("/api/project", { projectId: id, url, selfCheck: checks }); setMsg(r.ok ? "Project saved." : r.data.error); router.refresh(); }}>Save project</Button>
      <p role="status">{msg}</p>
    </div>
  );
}

export function ShareToggle({ isPublic }: { isPublic: boolean }) {
  const router = useRouter();
  return <Button onClick={async () => { await post("/api/passport", { isPublic: !isPublic }); router.refresh(); }}>{isPublic ? "Stop sharing" : "Create public link"}</Button>;
}

export function Test({ stage }: { stage: string }) {
  const [qs, setQs] = React.useState<{ q: string; options: string[] }[]>([]);
  const [answers, setAnswers] = React.useState<number[]>([]);
  const [msg, setMsg] = React.useState("Loading the test...");
  React.useEffect(() => {
    fetch(`/api/assessment/${stage}`).then((r) => r.json()).then((d) => { setQs(d.questions ?? []); setMsg(d.error ?? ""); }).catch(() => setMsg("The test did not load. Refresh the page."));
  }, [stage]);
  return (
    <div className="space-y-6">
      {qs.map((q, i) => (
        <fieldset key={q.q}>
          <legend className="mb-2 font-bold">{q.q}</legend>
          {q.options.map((o, j) => (
            <label key={o} className="flex gap-2 py-1">
              <input type="radio" name={`q${i}`} onChange={() => setAnswers((a) => { const n = [...a]; n[i] = j; return n; })} />{o}
            </label>
          ))}
        </fieldset>
      ))}
      {qs.length > 0 && <Button onClick={async () => { const r = await post(`/api/assessment/${stage}`, { answers: qs.map((_, i) => answers[i] ?? -1) }); setMsg(r.ok ? `You scored ${r.data.correct}/${r.data.total}. ${stage === "baseline" ? "Start with the first stage you find hard." : r.data.passed ? "Stage passed." : "You need 80% to pass."}` : r.data.error); }}>Check my answers</Button>}
      <p role="status" className="font-bold">{msg}</p>
    </div>
  );
}
