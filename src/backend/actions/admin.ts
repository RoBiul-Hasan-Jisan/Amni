"use server";
import { revalidatePath } from "next/cache";
import { collections } from "@/backend/lib/db";
import { adminId, PRO_DAYS } from "@/backend/lib/billing";

const MOVES: Record<string, string> = { paid: "pending", rejected: "pending", refunded: "paid" };

export async function decide(form: FormData) {
  const actorId = await adminId();
  const to = String(form.get("to"));
  if (!actorId || !Object.hasOwn(MOVES, to)) return;
  // One atomic update: the status filter stops a decision being applied twice.
  await (await collections()).payments.updateOne(
    { _id: String(form.get("id")), status: MOVES[to] },
    {
      $set: { status: to, ...(to === "paid" ? { paidUntil: new Date(Date.now() + PRO_DAYS * 86_400_000) } : {}) },
      $push: { events: { type: to, actorId, at: new Date() } },
    },
  );
  revalidatePath("/admin");
}

export async function review(form: FormData) {
  if (!(await adminId())) return;
  const status = String(form.get("status"));
  const feedback = String(form.get("feedback") ?? "").trim().slice(0, 2000);
  if (!["meets", "revise"].includes(status) || !feedback) return;
  // Ignore the review if the learner resubmitted after the page was loaded.
  await (await collections()).projects.updateOne({ _id: String(form.get("id")), url: String(form.get("url")) }, { $set: { status, feedback } });
  revalidatePath("/admin");
}
