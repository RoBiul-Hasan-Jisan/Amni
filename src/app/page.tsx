import Image from "next/image";
import Link from "next/link";
import { Button } from "@/frontend/components/ui/button";
import { Logo } from "@/frontend/components/study/logo";
import { Mascot, type Pose } from "@/frontend/components/study/mascot";
import { topics } from "@/shared/topics-data";

const lessons = topics.reduce((n, t) => n + t.subtopics.length, 0);

const FEATURES: { pose: Pose; blob: string; title: string; body: string }[] = [
  { pose: "highlight", blob: "bg-[#c9f0d3]", title: "Explained, then shown", body: "A plain-language explanation first, then a visualization you can step through." },
  { pose: "papers", blob: "bg-[#ffd9a8]", title: "Code in context", body: "Examples in Python, JavaScript, Java and C++, so you see the idea and not just one language’s syntax." },
  { pose: "detective", blob: "bg-[#bfe6ff]", title: "Built for recall", body: "Short quizzes and a Blind 75 track turn lessons into something you can use in an interview." },
  { pose: "stones", blob: "bg-[#d9ccff]", title: "Climb module by module", body: `${topics.length} modules and ${lessons} lessons, from arrays to machine learning.` },
];

export default function HomePage() {
  return (
    <div className="bg-white">
      <header className="fixed inset-x-0 top-0 z-40 bg-white/75 backdrop-blur-xl">
        <div className="mx-auto flex h-16 max-w-6xl items-center justify-between px-5">
          <Logo />
          <nav className="flex items-center gap-2">
            <Button asChild variant="ghost" size="sm"><Link href="/learn">Curriculum</Link></Button>
            <Button asChild size="sm"><Link href="/sign-in">Sign in</Link></Button>
          </nav>
        </div>
      </header>

      <section className="relative isolate flex min-h-[min(60rem,100svh)] flex-col items-center overflow-hidden bg-[#d3eefc] px-5 pt-28 text-center">
        <Image src="/scenes/meadow.webp" alt="" fill priority sizes="100vw" className="-z-10 object-cover object-bottom" />
        <h1 className="max-w-3xl text-5xl leading-[1.05] lg:text-7xl">Learn computer science like an engineer</h1>
        <p className="mt-4 max-w-xl text-lg text-muted-foreground">Structured lessons, working code and visual explanations for the ideas that are usually hand-waved.</p>
        <div className="mt-7 flex flex-col gap-3 sm:flex-row">
          <Button asChild size="lg"><Link href="/learn">Start learning free</Link></Button>
          <Button asChild size="lg" variant="secondary"><Link href="/sign-up">Create account</Link></Button>
        </div>
        <Mascot cycle={["rocket", "hero"]} size={300} priority className="mt-auto mb-8 max-sm:h-56! max-sm:w-56!" />
      </section>

      <section className="bg-linear-to-b from-[#eaf7dc] via-[#fff8e6] to-[#d3eefc]">
        <div className="mx-auto flex max-w-5xl flex-col gap-16 px-5 py-20">
          {FEATURES.map((f, i) => (
            <div key={f.title} className="grid items-center gap-8 md:grid-cols-2">
              <div className={`relative flex justify-center ${i % 2 ? "md:order-2" : ""}`}>
                <span aria-hidden="true" className={`absolute inset-0 m-auto h-64 w-72 rounded-[42%_58%_60%_40%/58%_42%_58%_42%] ${f.blob}`} />
                <Mascot pose={f.pose} size={280} />
              </div>
              <div>
                <h2 className="text-3xl sm:text-4xl">{f.title}</h2>
                <p className="mt-3 text-lg text-muted-foreground">{f.body}</p>
              </div>
            </div>
          ))}
        </div>
      </section>

      <section className="relative isolate flex min-h-[40rem] flex-col items-center justify-center px-5 pb-40 pt-12 text-center">
        <Image src="/scenes/castle.webp" alt="" fill sizes="100vw" className="-z-10 object-cover object-[78%_100%]" />
        <Mascot cycle={["wave", "jump"]} size={190} />
        <h2 className="mt-3 rounded-3xl bg-white/85 px-6 py-2 text-4xl">Your desk is ready</h2>
        <p className="mt-3 max-w-sm rounded-3xl bg-white/85 px-5 py-3">Create a free account and your lessons and quiz scores follow you to every device.</p>
        <Button asChild size="lg" className="mt-6"><Link href="/sign-up">Sign up free</Link></Button>
      </section>

      <footer className="bg-[#dff0c4]">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-4 px-5 py-8">
          <Logo size={32} />
          <nav className="flex gap-5 font-bold text-muted-foreground">
            <a href="https://github.com/RoBiul-Hasan-Jisan">GitHub</a>
            <a href="https://www.linkedin.com/in/robiul-hasan-jisan-45766228b/">LinkedIn</a>
            <a href="mailto:contact@amni.dev">Email</a>
          </nav>
          <span className="meta-label">© {new Date().getFullYear()} Amni</span>
        </div>
      </footer>
    </div>
  );
}
