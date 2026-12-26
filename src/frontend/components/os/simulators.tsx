"use client";
import * as React from "react";
import { Button } from "@/frontend/components/ui/button";
import { allocate, banker, replacePages, schedule, type Algo, type Proc } from "@/shared/os-sim";

const COLORS = ["bg-orange-300", "bg-sky-300", "bg-green-300", "bg-purple-300", "bg-pink-300", "bg-yellow-300"];
const box = "rounded-lg border-2 border-border bg-background p-2";

function Pick<T extends string>({ options, value, onChange }: { options: readonly T[]; value: T; onChange: (v: T) => void }) {
  return <div className="flex flex-wrap gap-2">{options.map((o) => <Button key={o} variant={o === value ? "default" : "outline"} aria-pressed={o === value} onClick={() => onChange(o)}>{o}</Button>)}</div>;
}
function Num({ label, value, onChange, min = 0, max = 99 }: { label: string; value: number; onChange: (n: number) => void; min?: number; max?: number }) {
  return <input type="number" aria-label={label} className={`${box} w-20`} value={value} min={min} max={max} onChange={(e) => onChange(Math.min(max, Math.max(min, Math.floor(+e.target.value) || min)))} />;
}
function List({ label, text, onChange }: { label: string; text: string; onChange: (s: string) => void }) {
  return <label className="block font-bold">{label}<input className={`${box} mt-1 w-full font-normal`} value={text} onChange={(e) => onChange(e.target.value)} /></label>;
}
const nums = (s: string) => (s.match(/\d+/g) ?? []).slice(0, 30).map(Number);
function Stepper({ step, max, set }: { step: number; max: number; set: (n: number) => void }) {
  return (
    <div className="flex items-center gap-3">
      <Button onClick={() => set(step >= max ? 0 : step + 1)}>{step >= max ? "Restart" : "Next step"}</Button>
      <input type="range" aria-label="Step" className="flex-1" min={0} max={max} value={step} onChange={(e) => set(+e.target.value)} />
      <span>{step}/{max}</span>
    </div>
  );
}

export function Scheduling() {
  const [ps, setPs] = React.useState<Proc[]>([{ at: 0, burst: 5, pri: 2 }, { at: 1, burst: 3, pri: 1 }, { at: 2, burst: 1, pri: 3 }]);
  const [algo, setAlgo] = React.useState<Algo>("FCFS");
  const [quantum, setQuantum] = React.useState(2);
  const [step, setStep] = React.useState(0);
  const line = schedule(ps, algo, quantum);
  const edit = (i: number, k: keyof Proc, v: number) => { setPs(ps.map((p, j) => (j === i ? { ...p, [k]: v } : p))); setStep(0); };
  const rows = ps.map((p, i) => { const turn = line.lastIndexOf(i) + 1 - p.at; return { turn, wait: turn - p.burst }; });
  const avg = (rows.reduce((a, r) => a + r.wait, 0) / ps.length).toFixed(2);
  return (
    <div className="space-y-4">
      <Pick options={["FCFS", "SJF", "SRTF", "Priority", "Round robin"] as const} value={algo} onChange={(a) => { setAlgo(a); setStep(0); }} />
      {algo === "Round robin" && <p>Time quantum <Num label="Time quantum" value={quantum} min={1} onChange={setQuantum} /></p>}
      {ps.map((p, i) => (
        <p key={i} className="flex flex-wrap items-center gap-2">
          <span className={`${COLORS[i]} rounded px-2 text-black`}>P{i + 1}</span>
          arrives <Num label={`P${i + 1} arrival`} value={p.at} max={30} onChange={(v) => edit(i, "at", v)} />
          needs <Num label={`P${i + 1} burst`} value={p.burst} min={1} max={20} onChange={(v) => edit(i, "burst", v)} />
          priority <Num label={`P${i + 1} priority`} value={p.pri} onChange={(v) => edit(i, "pri", v)} />
        </p>
      ))}
      <Button variant="outline" disabled={ps.length >= 6} onClick={() => { setPs([...ps, { at: 3, burst: 2, pri: 2 }]); setStep(0); }}>Add process</Button>{" "}
      <Button variant="outline" disabled={ps.length <= 1} onClick={() => { setPs(ps.slice(0, -1)); setStep(0); }}>Remove process</Button>
      <Stepper step={Math.min(step, line.length)} max={line.length} set={setStep} />
      <div className="flex overflow-x-auto pb-2" aria-label="Gantt chart">
        {line.slice(0, step).map((p, t) => <div key={t} className={`w-10 shrink-0 border border-border py-2 text-center text-black ${p < 0 ? "bg-gray-200" : COLORS[p]}`}>{p < 0 ? "idle" : `P${p + 1}`}<div className="text-xs">{t}</div></div>)}
      </div>
      {step >= line.length && <p><b>Average waiting time: {avg}.</b> {rows.map((r, i) => `P${i + 1} waited ${r.wait}, turnaround ${r.turn}`).join("; ")}. Lower priority number runs first.</p>}
    </div>
  );
}

export function Deadlock() {
  const alloc = [[0, 1, 0], [2, 0, 0], [3, 0, 2], [2, 1, 1]], need = [[7, 4, 3], [1, 2, 2], [6, 0, 0], [0, 1, 1]];
  const [avail, setAvail] = React.useState([3, 3, 2]);
  const [step, setStep] = React.useState(0);
  const { safe, order } = banker(alloc, need, avail);
  const finished = order.slice(0, step).map((o) => o.p);
  return (
    <div className="space-y-4">
      <p className="flex flex-wrap items-center gap-2">Free resources A, B, C: {avail.map((v, r) => <Num key={r} label={`Free ${"ABC"[r]}`} value={v} onChange={(n) => { setAvail(avail.map((x, i) => (i === r ? n : x))); setStep(0); }} />)}</p>
      <table className="w-full text-center">
        <thead><tr><th>Process</th><th>Holds (A B C)</th><th>Still needs</th><th>State</th></tr></thead>
        <tbody>{alloc.map((a, p) => <tr key={p} className={finished.includes(p) ? "bg-green-200 text-black" : ""}><td>P{p}</td><td>{a.join(" ")}</td><td>{need[p].join(" ")}</td><td>{finished.includes(p) ? "finished" : "waiting"}</td></tr>)}</tbody>
      </table>
      <Stepper step={Math.min(step, order.length)} max={order.length} set={setStep} />
      {step > 0 && order[step - 1] && <p>P{order[step - 1].p} can finish and returns what it holds. Free is now {order[step - 1].work.join(" ")}.</p>}
      {step >= order.length && <p className="font-bold">{safe ? `Safe state. Order: ${order.map((o) => "P" + o.p).join(", ")}` : "Unsafe state: the remaining processes cannot be guaranteed to finish. A deadlock is possible."}</p>}
    </div>
  );
}

export function Memory() {
  const [blocks, setBlocks] = React.useState("100, 500, 200, 300, 600");
  const [reqs, setReqs] = React.useState("212, 417, 112, 426");
  const [fit, setFit] = React.useState<"First" | "Best" | "Worst">("First");
  const b = nums(blocks).slice(0, 8), r = nums(reqs).slice(0, 8);
  const { placed, free } = allocate(b, r, fit);
  return (
    <div className="space-y-4">
      <List label="Free block sizes (KB)" text={blocks} onChange={setBlocks} />
      <List label="Process sizes (KB), in arrival order" text={reqs} onChange={setReqs} />
      <Pick options={["First", "Best", "Worst"] as const} value={fit} onChange={setFit} />
      {b.map((size, i) => (
        <div key={i} className="flex h-10 overflow-hidden rounded-lg border-2 border-border">
          {r.map((s, p) => placed[p] === i && <div key={p} style={{ width: `${(s / size) * 100}%` }} className={`${COLORS[p % 6]} overflow-hidden text-center text-sm text-black`}>P{p + 1} {s}</div>)}
          <div className="flex-1 self-center px-2 text-sm">{free[i]} of {size} free</div>
        </div>
      ))}
      <p className="font-bold">{r.filter((_, p) => placed[p] < 0).length ? `Could not place: ${r.map((s, p) => (placed[p] < 0 ? `P${p + 1} (${s})` : "")).filter(Boolean).join(", ")}` : "Every process was placed."}</p>
    </div>
  );
}

export function Paging() {
  const [text, setText] = React.useState("7 0 1 2 0 3 0 4 2 3 0 3 2");
  const [frames, setFrames] = React.useState(3);
  const [algo, setAlgo] = React.useState<"FIFO" | "LRU" | "Optimal">("FIFO");
  const [step, setStep] = React.useState(0);
  const run = replacePages(nums(text), frames, algo);
  const shown = run.slice(0, step);
  return (
    <div className="space-y-4">
      <List label="Page requests" text={text} onChange={(s) => { setText(s); setStep(0); }} />
      <p>Memory frames <Num label="Frames" value={frames} min={1} max={7} onChange={setFrames} /></p>
      <Pick options={["FIFO", "LRU", "Optimal"] as const} value={algo} onChange={setAlgo} />
      <Stepper step={Math.min(step, run.length)} max={run.length} set={setStep} />
      <div className="flex gap-1 overflow-x-auto pb-2">
        {shown.map((s, t) => (
          <div key={t} className={`w-12 shrink-0 rounded-lg p-1 text-center text-black ${s.fault ? "bg-red-200" : "bg-green-200"}`}>
            <b>{s.page}</b>
            {Array.from({ length: frames }, (_, i) => <div key={i} className="border-t border-black/30">{s.frames[i] ?? "."}</div>)}
            <div className="text-xs">{s.fault ? "fault" : "hit"}</div>
          </div>
        ))}
      </div>
      <p className="font-bold">Page faults: {shown.filter((s) => s.fault).length}. Hits: {shown.filter((s) => !s.fault).length}.</p>
    </div>
  );
}

export function Disk() {
  const [mode, setMode] = React.useState<"Contiguous" | "Linked" | "Indexed">("Contiguous");
  const [files, setFiles] = React.useState<{ id: number; blocks: number[] }[]>([]);
  const [size, setSize] = React.useState(4);
  const [msg, setMsg] = React.useState("Create a few files, delete one, then try a bigger file.");
  const owner = Array.from({ length: 32 }, (_, i) => files.find((f) => f.blocks.includes(i)));
  const create = () => {
    const free = owner.flatMap((o, i) => (o ? [] : [i]));
    const count = size + (mode === "Indexed" ? 1 : 0);
    const start = free.find((s) => Array.from({ length: count }, (_, k) => s + k).every((x) => free.includes(x)));
    const blocks = mode === "Contiguous" ? (start === undefined ? null : Array.from({ length: count }, (_, k) => start + k)) : free.length >= count ? free.slice(0, count) : null;
    if (!blocks) return setMsg(free.length >= count ? `${free.length} blocks are free, but not ${count} in a row. This is external fragmentation.` : "The disk is full.");
    const id = 1 + Math.max(0, ...files.map((f) => f.id));
    setFiles([...files, { id, blocks }]);
    setMsg(mode === "Indexed" ? `File ${id}: block ${blocks[0]} is the index, listing ${blocks.slice(1).join(", ")}.` : mode === "Linked" ? `File ${id}: ${blocks.join(" points to ")}.` : `File ${id}: starts at ${blocks[0]}, length ${size}.`);
  };
  return (
    <div className="space-y-4">
      <Pick options={["Contiguous", "Linked", "Indexed"] as const} value={mode} onChange={(m) => { setMode(m); setFiles([]); setMsg("Empty disk."); }} />
      <p className="flex flex-wrap items-center gap-2">File size in blocks <Num label="File size" value={size} min={1} max={16} onChange={setSize} /><Button onClick={create}>Create file</Button></p>
      <div className="grid grid-cols-8 gap-1">{owner.map((f, i) => <div key={i} className={`${box} text-center text-sm ${f ? `${COLORS[(f.id - 1) % 6]} text-black` : ""}`}>{i}</div>)}</div>
      <p role="status" className="font-bold">{msg}</p>
      <div className="flex flex-wrap gap-2">{files.map((f) => <Button key={f.id} variant="outline" onClick={() => setFiles(files.filter((x) => x.id !== f.id))}>Delete file {f.id}</Button>)}</div>
    </div>
  );
}
