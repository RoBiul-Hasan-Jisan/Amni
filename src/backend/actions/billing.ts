"use server";
import { revalidatePath } from "next/cache";
import { auth } from "@/backend/lib/auth";
import { collections, newId } from "@/backend/lib/db";
import { PRO_PRICE_BDT } from "@/backend/lib/billing";

export async function submit(form: FormData) {
  const userId = (await auth())?.user?.id;
  const reference = String(form.get("reference") ?? "").trim().toUpperCase();
  if (!userId || !/^[A-Z0-9-]{6,40}$/.test(reference)) return;
  const { payments } = await collections();
  try {
    await payments.insertOne({ _id: newId(), userId, reference, amountBdt: PRO_PRICE_BDT, status: "pending", createdAt: new Date(), events: [{ type: "submitted", actorId: userId, at: new Date() }] });
  } catch (e) {
    // 11000: this ID was already used, or a payment is already waiting
    if ((e as { code?: number }).code !== 11000) throw e;
  }
  revalidatePath("/billing");
}

export async function requestRefund(form: FormData) {
  const userId = (await auth())?.user?.id;
  if (!userId) return;
  await (await collections()).payments.updateOne(
    { _id: String(form.get("id")), userId, status: "paid", "events.type": { $ne: "refund_requested" } },
    { $push: { events: { type: "refund_requested", actorId: userId, at: new Date() } } },
  );
  revalidatePath("/billing");
}
