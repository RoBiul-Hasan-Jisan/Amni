import { Quiz } from "@/frontend/components/learn/quiz";
import { Deadlock, Disk, Memory, Paging, Scheduling } from "./simulators";

type Q = [string, string[], number, string];
const LESSONS: Record<string, { intro: string; Sim: () => React.ReactNode; task: string; quiz: Q[] }> = {
  "cpu-scheduling": { intro: "The scheduler chooses which ready process gets the CPU. Waiting time is turnaround time minus the CPU time needed.", Sim: Scheduling,
    task: "Make P1 need 12 units. Compare the average waiting time of FCFS and SJF.", quiz: [
    ["Which algorithm uses a time quantum?", ["Round robin", "FCFS", "SJF"], 0, "Each process runs for at most one quantum per turn."],
    ["A long job arrives first and short jobs wait behind it. This is", ["the convoy effect", "thrashing", "paging"], 0, "It is typical of FCFS."],
    ["Which can leave a long job waiting forever?", ["SJF with a steady stream of short jobs", "FCFS", "Round robin"], 0, "This is starvation."]] },
  deadlocks: { intro: "A deadlock needs mutual exclusion, hold and wait, no preemption and circular wait, all at once. The Banker's algorithm checks whether every process can still finish.", Sim: Deadlock,
    task: "Set all free resources to 0, then raise them until the state becomes safe.", quiz: [
    ["Breaking any one of the four conditions", ["prevents deadlock", "causes deadlock", "has no effect"], 0, "All four are required."],
    ["An unsafe state means", ["deadlock is possible", "deadlock has certainly happened", "memory is full"], 0, "Unsafe is a risk, not a certainty."]] },
  "memory-management": { intro: "The operating system places each process in a free block. First fit takes the first that fits, best fit the smallest that fits, worst fit the largest.", Sim: Memory,
    task: "Find which strategy places all four processes.", quiz: [
    ["Best fit chooses", ["the smallest block that fits", "the first block", "the largest block"], 0, "It leaves the smallest leftover."],
    ["Enough total memory is free but no single block is large enough. This is", ["external fragmentation", "internal fragmentation", "a page hit"], 0, "The free space is split up."]] },
  "virtual-memory": { intro: "Virtual memory keeps only some pages in RAM. Asking for a missing page causes a page fault, and a replacement rule picks which page to remove.", Sim: Paging,
    task: "Try 1 2 3 4 1 2 5 1 2 3 4 5 with FIFO, using 3 frames and then 4.", quiz: [
    ["LRU removes the page", ["unused for the longest time", "loaded most recently", "with the largest number"], 0, "It uses the past to guess the future."],
    ["More frames causing more faults under FIFO is called", ["Belady's anomaly", "starvation", "thrashing"], 0, "LRU and Optimal do not have it."],
    ["Why is Optimal not used in real systems?", ["It needs future requests", "It is too simple", "It needs no memory"], 0, "It serves as a benchmark."]] },
  "file-systems": { intro: "A file system records which disk blocks belong to each file. Blocks can be contiguous, linked one to the next, or listed in an index block.", Sim: Disk,
    task: "In contiguous mode create three files of 8, delete the middle one, then create a file of 10.", quiz: [
    ["Which suffers external fragmentation most?", ["Contiguous", "Linked", "Indexed"], 0, "It needs one unbroken run."],
    ["Linked allocation is weak at", ["jumping to the middle of a file", "growing a file", "using scattered blocks"], 0, "You must follow the links in order."]] },
};

export const hasOsLesson = (slug: string) => Object.hasOwn(LESSONS, slug);

export function OsLesson({ slug }: { slug: string }) {
  const { intro, Sim, task, quiz } = LESSONS[slug];
  return (
    <div className="space-y-8">
      <p className="text-lg">{intro}</p>
      <section className="rounded-2xl border-2 border-border bg-card p-4"><h2 className="mb-3 text-xl">Try it yourself</h2><Sim /></section>
      <p><b>Challenge:</b> {task}</p>
      <Quiz key={slug} title="Check yourself" questions={quiz.map(([question, options, correctAnswer, explanation], id) => ({ id, question, options, correctAnswer, explanation }))} />
    </div>
  );
}
