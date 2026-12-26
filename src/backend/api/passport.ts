import { randomUUID } from "crypto";
import { NextResponse } from "next/server";
import { auth } from "@/backend/lib/auth";
import { collections } from "@/backend/lib/db";

export async function POST(req: Request) {
  const userId = (await auth())?.user?.id;
  if (!userId) return NextResponse.json({ error: "Sign in first." }, { status: 401 });
  const isPublic = (await req.json().catch(() => null))?.isPublic === true;
  // A new link each time sharing is turned on, so revoked links stay dead.
  const data = isPublic ? { isPublic, shareId: randomUUID() } : { isPublic };
  const { passports } = await collections();
  await passports.updateOne(
    { _id: userId },
    { $set: data, ...(isPublic ? {} : { $setOnInsert: { shareId: randomUUID() } }) },
    { upsert: true },
  );
  return NextResponse.json({ ok: true });
}
