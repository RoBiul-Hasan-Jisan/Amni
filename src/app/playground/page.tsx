"use client";
import * as React from "react";
import { Button } from "@/frontend/components/ui/button";
import { deadlocked, empty, holder, kill, MEMORY, spawn, tick, type Algo, type OS, type Proc, type Res } from "@/shared/os-playground";

const COLORS = ["bg-orange-300", "bg-sky-300", "bg-green-300", "bg-purple-300", "bg-pink-300", "bg-yellow-300"];
const color = (id: number) => COLORS[(id - 1) % COLORS.length];
const card = "rounded-2xl border-2 border-border bg-card p-4";

export default function Playground() {
  const [os, setOs] = React.useState<OS>(empty);
  const [algo, setAlgo] = React.useState<Algo>("Round robin");
  const [running, setRunning] = React.useState(false);
  const [delay, setDelay] = React.useState(800);
  const [won, setWon] = React.useState<string[]>([]);
  const dead = deadlocked(os);

  React.useEffect(() => {
    if (!running) return;
    const t = setInterval(() => setOs((s) => tick(s, algo)), delay);
    return () => clearInterval(t);
  }, [running, algo, delay]);

  const goals = {
    "Finish 3 processes": os.finished >= 3,
    "Make a process wait for memory": os.procs.some((p) => p.state === "new"),
    "Cause a deadlock": dead.length > 0,
    "Break a deadlock by killing a process": won.includes("Cause a deadlock") && dead.length === 0 && os.log.some((l) => l.includes("killed")),
  };
  const fresh = Object.entries(goals).filter(([name, ok]) => ok && !won.includes(name)).map(([name]) => name);
  if (fresh.length) setWon([...won, ...fresh]);

  const add = (size: number, burst: number, needs: Res[] = []) => setOs((s) => spawn(s, size, burst, needs));
  const chip = (p: Proc) => (
    <button key={p.id} onClick={() => setOs((s) => kill(s, p.id))} title="Kill this process" aria-label={`Kill P${p.id}`}
      className={`${color(p.id)} rounded-xl px-3 py-2 text-left text-black ${dead.includes(p.id) ? "ring-4 ring-red-600" : ""}`}>
      <b>P{p.id}</b> {p.left}/{p.burst} left ✕
    </button>
  );
  const group = (title: string, state: Proc["state"], list = os.procs.filter((p) => p.state === state)) => (
    <section className={card}><h2 className="mb-2 text-lg">{title}</h2><div className="flex min-h-10 flex-wrap gap-2">{list.length ? list.map(chip) : <span className="text-muted-foreground">Empty</span>}</div></section>
  );
  const ready = os.queue.map((id) => os.procs.find((p) => p.id === id)!).filter((p) => p.state === "ready");

  return (
    <div className="mx-auto max-w-5xl space-y-4 p-4 lg:p-8">
      <h1 className="text-4xl">OS Playground</h1>
      <p>You run the computer. Add processes, watch the scheduler, and click any process to kill it.</p>
      <div className="flex flex-wrap gap-2">
        <Button onClick={() => add(12, 4)}>Small job (12 MB)</Button>
        <Button onClick={() => add(32, 10)}>Big job (32 MB)</Button>
        <Button onClick={() => add(12, 5, ["Printer", "Scanner"])}>Copy job: printer, then scanner</Button>
        <Button onClick={() => add(12, 5, ["Scanner", "Printer"])}>Scan job: scanner, then printer</Button>
      </div>
      <div className="flex flex-wrap items-center gap-2">
        <Button onClick={() => setRunning(!running)}>{running ? "Pause" : "Run"}</Button>
        <Button variant="outline" disabled={running} onClick={() => setOs((s) => tick(s, algo))}>One step</Button>
        <Button variant="outline" onClick={() => { setOs(empty()); setRunning(false); }}>Reset computer</Button>
        {(["FCFS", "SJF", "Round robin"] as const).map((a) => <Button key={a} variant={a === algo ? "default" : "outline"} aria-pressed={a === algo} onClick={() => setAlgo(a)}>{a}</Button>)}
        <label className="flex items-center gap-2">Speed<input type="range" min={200} max={1500} step={100} value={1700 - delay} onChange={(e) => setDelay(1700 - +e.target.value)} /></label>
      </div>
      {dead.length > 0 && <p role="alert" className="rounded-xl bg-red-200 p-3 font-bold text-black">Deadlock: {dead.map((i) => `P${i}`).join(" and ")} are each waiting for a device the other holds. Kill one of them.</p>}
      <div className="grid gap-4 md:grid-cols-3">
        {group("CPU", "running")}
        {group("Ready queue", "ready", ready)}
        {group("Blocked on a device", "blocked")}
      </div>
      <section className={card}>
        <h2 className="mb-2 text-lg">Memory ({MEMORY} MB)</h2>
        <div className="relative h-12 overflow-hidden rounded-lg border-2 border-border">
          {os.procs.filter((p) => p.state !== "new").map((p) => <div key={p.id} className={`${color(p.id)} absolute inset-y-0 border-r border-black/40 text-center text-black transition-all`} style={{ left: `${(p.start / MEMORY) * 100}%`, width: `${(p.size / MEMORY) * 100}%` }}>P{p.id}</div>)}
        </div>
      </section>
      {os.procs.some((p) => p.state === "new") && group("Waiting for memory", "new")}
      <section className={card}>
        <h2 className="mb-2 text-lg">Devices and CPU history</h2>
        <p>{(["Printer", "Scanner"] as const).map((r) => `${r}: ${holder(os, r) ? `held by P${holder(os, r)!.id}` : "free"}`).join(". ")}</p>
        <div className="mt-2 flex h-9 overflow-x-auto">{os.line.map((id, i) => <div key={i} className={`w-8 shrink-0 border border-border text-center text-xs leading-8 text-black ${id ? color(id) : "bg-gray-200"}`}>{id ? `P${id}` : ""}</div>)}</div>
        <ul aria-live="polite" className="mt-2 text-sm">{os.log.map((l, i) => <li key={i}>{l}</li>)}</ul>
      </section>
      <section className={card}>
        <h2 className="mb-2 text-lg">Challenges: {won.length} of 4</h2>
        <ul>{Object.keys(goals).map((g) => <li key={g}>{won.includes(g) ? "✅" : "⬜"} {g}</li>)}</ul>
        <p className="mt-2 text-sm text-muted-foreground">Stuck on deadlock? Use Round robin and add one copy job and one scan job. Then try the same with FCFS and compare.</p>
      </section>
    </div>
  );
}
