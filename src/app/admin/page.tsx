import { notFound } from "next/navigation";
import { collections } from "@/backend/lib/db";
import { adminId, isPro, PRO_DAYS } from "@/backend/lib/billing";
import { Button } from "@/frontend/components/ui/button";
import { decide, review } from "@/backend/actions/admin";

export default async function Admin() {
  if (!(await adminId())) notFound();
  const c = await collections();
  const payments = await c.payments.find({ status: { $in: ["pending", "paid"] } }).sort({ createdAt: -1 }).toArray();
  const submitted = await c.projects.find({ status: "submitted" }).toArray();
  const users = await c.users.find({ _id: { $in: [...payments, ...submitted].map((x) => x.userId) } }).toArray();
  const email = (id: string) => users.find((u) => u._id === id)?.email;
  const pro = await Promise.all(submitted.map((s) => isPro(s.userId)));
  const queue = submitted.filter((_, i) => pro[i]);
  return (
    <main className="mx-auto max-w-3xl space-y-4 p-5">
      <h1 className="text-3xl">Payments</h1>
      <p>Check each transaction in your payment account before approving. Send refund money before marking it refunded.</p>
      {payments.map((p) => (
        <form key={p._id} action={decide} className="flex flex-wrap items-center gap-2">
          <input type="hidden" name="id" value={p._id} />
          <span>{email(p.userId)}, ৳{p.amountBdt}, {p.reference}, {p.status}{p.events.some((e) => e.type === "refund_requested") && ", refund requested"}</span>
          {p.status === "pending" ? <><Button type="submit" name="to" value="paid">Approve</Button><Button type="submit" name="to" value="rejected" variant="outline">Reject</Button></> : <Button type="submit" name="to" value="refunded" variant="outline">Mark refunded</Button>}
        </form>
      ))}
      <h2 className="text-2xl">Pro project reviews</h2>
      {queue.length === 0 && <p>Nothing waiting.</p>}
      {queue.map((s) => (
        <form key={s._id} action={review} className="space-y-2">
          <input type="hidden" name="id" value={s._id} />
          <input type="hidden" name="url" value={s.url} />
          <p>{email(s.userId)}: <a className="underline" href={s.url} target="_blank" rel="noopener noreferrer">{s.url}</a></p>
          <textarea name="feedback" required aria-label="Feedback" className="w-full rounded-xl border-2 border-border bg-background p-2" />
          <Button type="submit" name="status" value="meets">Meets rubric</Button>{" "}
          <Button type="submit" name="status" value="revise" variant="outline">Ask for changes</Button>
        </form>
      ))}
    </main>
  );
}
