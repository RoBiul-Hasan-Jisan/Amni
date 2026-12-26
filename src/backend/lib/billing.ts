import { auth } from "@/backend/lib/auth";
import { collections } from "@/backend/lib/db";

export const PRO_PRICE_BDT = 399; // price test from the business plan
export const PRO_DAYS = 30;

export async function isPro(userId: string) {
  return !!(await (await collections()).payments.findOne({ userId, status: "paid", paidUntil: { $gt: new Date() } }));
}

// Admins are listed by user ID: email addresses are not verified yet.
export async function adminId() {
  const id = (await auth())?.user?.id;
  return id && (process.env.ADMIN_USER_IDS ?? "").split(",").includes(id) ? id : null;
}
