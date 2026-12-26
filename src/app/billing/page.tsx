import Link from "next/link";
import { redirect } from "next/navigation";
import { auth } from "@/backend/lib/auth";
import { collections } from "@/backend/lib/db";
import { isPro, PRO_DAYS, PRO_PRICE_BDT } from "@/backend/lib/billing";
import { PROJECTS, STAGES } from "@/shared/pathway";
import { Button } from "@/frontend/components/ui/button";
import { submit, requestRefund } from "@/backend/actions/billing";

export default async function Billing() {
  const userId = (await auth())?.user?.id;
  if (!userId) redirect("/sign-in");
  const c = await collections();
  const [pro, payments, attempts, projects] = await Promise.all([
    isPro(userId),
    c.payments.find({ userId }).sort({ createdAt: -1 }).toArray(),
    c.assessments.find({ userId }).toArray(),
    c.projects.find({ userId }).toArray(),
  ]);
  const how = process.env.PAYMENT_INSTRUCTIONS;
  return (
    <div className="mx-auto max-w-3xl space-y-6 p-5 lg:p-8">
      <h1 className="text-4xl">Amni Pro</h1>
      <p>Lessons, stage tests, projects and your Skill Passport are free. Pro adds a skill-gap report and a human review of your projects, for ৳{PRO_PRICE_BDT} per {PRO_DAYS} days. It does not renew automatically.</p>
      {pro ? (
        <section>
          <h2 className="mb-2 text-2xl">Your skill-gap report</h2>
          <ul>
            {STAGES.map((s) => {
              const tries = attempts.filter((a) => a.stageId === s.id);
              const best = Math.max(0, ...tries.map((a) => Math.round((a.correct / a.total) * 100)));
              return <li key={s.id} className="py-1">{s.title}: {tries.length === 0 ? "not tested yet" : best >= 80 ? `passed (${best}%)` : `best score ${best}%, review the lessons`} <Link className="underline" href="/pathway">Open pathway</Link></li>;
            })}
          </ul>
          <h2 className="mb-2 mt-5 text-2xl">Project reviews</h2>
          {projects.length === 0 && <p>Submit a project on the pathway page to get a review.</p>}
          {projects.map((p) => <p key={p._id}>{PROJECTS.find((x) => x.id === p.projectId)?.title}: {p.feedback ?? "waiting for review"}</p>)}
        </section>
      ) : !how ? (
        <p>Payments are not open yet.</p>
      ) : (
        <form action={submit} className="space-y-2">
          <p>{how}</p>
          <input name="reference" required minLength={6} maxLength={40} aria-label="Transaction ID" placeholder="Transaction ID" className="w-full rounded-xl border-2 border-border bg-background p-2" />
          <Button type="submit">Send for checking</Button>
        </form>
      )}
      <ul className="space-y-2">
        {payments.map((p) => (
          <li key={p._id} className="flex flex-wrap items-center gap-3">
            ৳{p.amountBdt}, {p.reference}: {p.status}
            {p.status === "paid" && (p.events.some((e) => e.type === "refund_requested") ? <span>Refund requested</span> : <form action={requestRefund}><input type="hidden" name="id" value={p._id} /><Button type="submit" variant="outline">Request refund</Button></form>)}
          </li>
        ))}
      </ul>
    </div>
  );
}
