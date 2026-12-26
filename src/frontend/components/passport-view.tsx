import { collections } from "@/backend/lib/db";
import { PROJECTS, STAGES } from "@/shared/pathway";

export async function PassportView({ userId }: { userId: string }) {
  const c = await collections();
  const [user, attempts, projects] = await Promise.all([
    c.users.findOne({ _id: userId }),
    c.assessments.find({ userId, passed: true }).sort({ createdAt: -1 }).toArray(),
    c.projects.find({ userId }).toArray(),
  ]);
  return (
    <section className="rounded-2xl border-2 border-border bg-card p-6">
      <h2 className="text-2xl">{user?.name ?? "Learner"}, AI Engineer pathway</h2>
      <h3 className="mt-5 text-lg">Stage tests</h3>
      <ul>
        {STAGES.map((s) => {
          const a = attempts.find((x) => x.stageId === s.id);
          return <li key={s.id} className="border-b border-border py-2">{s.title}: {a ? `passed ${a.correct}/${a.total} on ${a.createdAt.toISOString().slice(0, 10)}` : "not yet passed"}</li>;
        })}
      </ul>
      <h3 className="mt-5 text-lg">Projects</h3>
      <ul>
        {projects.length === 0 && <li>No projects submitted yet.</li>}
        {projects.map((p) => (
          <li key={p._id} className="py-2">
            <a className="underline" href={p.url} rel="noopener noreferrer nofollow" target="_blank">{PROJECTS.find((x) => x.id === p.projectId)?.title}</a>
            {" "}({p.status === "meets" ? "reviewer confirmed it meets the rubric" : p.status === "revise" ? "reviewer asked for changes" : "not yet reviewed"})
          </li>
        ))}
      </ul>
      <p className="mt-5 text-sm text-muted-foreground">Stage tests are short, unproctored multiple-choice checks. They are not a certificate.</p>
    </section>
  );
}
