import Link from "next/link";
import { auth } from "@/backend/lib/auth";
import { collections } from "@/backend/lib/db";
import { PROJECTS, STAGES } from "@/shared/pathway";
import { ProjectForm } from "@/frontend/components/pathway-forms";

export default async function Pathway() {
  const userId = (await auth())?.user?.id;
  const c = await collections();
  const [passed, projects] = userId
    ? await Promise.all([c.assessments.find({ userId, passed: true }).toArray(), c.projects.find({ userId }).toArray()])
    : [[], []];
  return (
    <div className="mx-auto max-w-3xl space-y-6 p-5 lg:p-8">
      <h1 className="text-4xl">Become an AI Engineer</h1>
      <p>Learn for free, pass each stage test, build two projects, then share your <Link className="underline" href="/passport">Skill Passport</Link>. New here? <Link className="underline" href="/pathway/test/baseline">Take the baseline check</Link>.</p>
      <ol className="list-decimal space-y-4 pl-6">
        {STAGES.map((s) => (
          <li key={s.id}>
            <h2 className="text-2xl">{s.title}</h2>
            <p className="my-1 flex flex-wrap gap-x-4">
              {s.lessons.map((l) => <Link key={l} className="underline" href={l}>{l.split("/").pop()!.replaceAll("-", " ")}</Link>)}
            </p>
            <Link className="font-bold underline" href={`/pathway/test/${s.id}`}>{passed.some((a) => a.stageId === s.id) ? "Passed. Retake test" : "Take stage test"}</Link>
          </li>
        ))}
      </ol>
      {PROJECTS.map((p) => (
        <section key={p.id} className="rounded-2xl border-2 border-border bg-card p-5">
          <h2 className="mb-3 text-xl">{p.title}</h2>
          {userId ? <ProjectForm id={p.id} rubric={p.rubric} url={projects.find((x) => x.projectId === p.id)?.url} /> : <Link className="underline" href="/sign-in">Sign in to submit this project</Link>}
        </section>
      ))}
    </div>
  );
}
