export type Res = "Printer" | "Scanner";
export type Algo = "FCFS" | "SJF" | "Round robin";
export type Proc = { id: number; size: number; burst: number; left: number; needs: Res[]; holds: Res[]; state: "new" | "ready" | "running" | "blocked"; start: number };
export type OS = { time: number; nextId: number; procs: Proc[]; queue: number[]; running: number | null; slice: number; finished: number; line: (number | null)[]; log: string[] };

export const MEMORY = 64;
export const empty = (): OS => ({ time: 0, nextId: 1, procs: [], queue: [], running: null, slice: 0, finished: 0, line: [], log: ["Add a process, then press Run."] });
const say = (s: OS, m: string) => { s.log = [`t=${s.time}: ${m}`, ...s.log].slice(0, 6); };
export const holder = (s: OS, r: Res) => s.procs.find((p) => p.holds.includes(r));

// Contiguous first-fit memory allocation.
function admit(s: OS) {
  for (const p of s.procs.filter((x) => x.state === "new")) {
    let start = 0;
    for (const o of s.procs.filter((x) => x.state !== "new").sort((a, b) => a.start - b.start)) {
      if (o.start - start >= p.size) break;
      start = o.start + o.size;
    }
    if (start + p.size > MEMORY) continue;
    p.start = start; p.state = "ready"; s.queue.push(p.id);
  }
}

export function spawn(old: OS, size: number, burst: number, needs: Res[]): OS {
  const s = structuredClone(old);
  if (s.procs.length >= 10) { say(s, "Process table is full."); return s; }
  const id = s.nextId++;
  s.procs.push({ id, size, burst, left: burst, needs, holds: [], state: "new", start: 0 });
  admit(s);
  say(s, s.procs.at(-1)!.state === "new" ? `P${id} is waiting for ${size} MB of free memory.` : `P${id} loaded into memory.`);
  return s;
}

function remove(s: OS, id: number) {
  s.procs = s.procs.filter((p) => p.id !== id);
  s.queue = s.queue.filter((q) => q !== id);
  if (s.running === id) s.running = null;
  // Wake everything blocked. It blocks again if its device is still busy.
  for (const p of s.procs) if (p.state === "blocked") { p.state = "ready"; s.queue.push(p.id); }
  admit(s);
}

export function kill(old: OS, id: number): OS {
  const s = structuredClone(old);
  remove(s, id);
  say(s, `P${id} was killed. Its memory and devices are free.`);
  return s;
}

// The device a process needs now: the first at once, the second after 2 units of work.
export const wanted = (p: Proc) => p.needs.find((r, i) => !p.holds.includes(r) && p.burst - p.left >= i * 2);

export function tick(old: OS, algo: Algo): OS {
  const s = structuredClone(old);
  let run: Proc | undefined;
  while (!run) {
    if (s.running === null) {
      if (algo === "SJF") s.queue.sort((a, b) => s.procs.find((p) => p.id === a)!.left - s.procs.find((p) => p.id === b)!.left);
      s.running = s.queue.shift() ?? null; s.slice = 0;
    }
    const p = s.procs.find((x) => x.id === s.running);
    if (!p) break;
    const r = wanted(p);
    if (r && holder(s, r)) { p.state = "blocked"; s.running = null; say(s, `P${p.id} is blocked: ${r} is held by P${holder(s, r)!.id}.`); continue; }
    if (r) p.holds.push(r);
    p.state = "running"; run = p;
  }
  s.line = [...s.line, run?.id ?? null].slice(-30);
  s.time++;
  if (run) {
    run.left--; s.slice++;
    if (run.left === 0) { remove(s, run.id); s.finished++; say(s, `P${run.id} finished.`); }
    else if (algo === "Round robin" && s.slice >= 2) { run.state = "ready"; s.queue.push(run.id); s.running = null; }
  }
  return s;
}

// Deadlock: following "waits for the holder of" leads back to a process already seen.
export function deadlocked(s: OS): number[] {
  for (const first of s.procs) {
    const seen: number[] = [];
    let p: Proc | undefined = first;
    while (p && p.state === "blocked") {
      if (seen.includes(p.id)) return seen.slice(seen.indexOf(p.id));
      seen.push(p.id);
      const r = wanted(p);
      p = r ? holder(s, r) : undefined;
    }
  }
  return [];
}
