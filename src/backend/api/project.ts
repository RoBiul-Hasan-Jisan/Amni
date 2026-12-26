import { NextResponse } from "next/server";
import { z } from "zod";
import { auth } from "@/backend/lib/auth";
import { collections, newId } from "@/backend/lib/db";
import { PROJECTS } from "@/shared/pathway";

const schema = z.object({
  projectId: z.string().refine((id) => PROJECTS.some((p) => p.id === id)),
  url: z.string().url().startsWith("https://").max(300),
  selfCheck: z.array(z.number().int().min(0).max(3)).max(4),
});

export async function POST(req: Request) {
  const userId = (await auth())?.user?.id;
  if (!userId) return NextResponse.json({ error: "Sign in to submit." }, { status: 401 });
  const p = schema.safeParse(await req.json().catch(() => null));
  if (!p.success) return NextResponse.json({ error: "Enter a link that starts with https://" }, { status: 400 });
  const { projectId, url } = p.data;
  const data = { url, selfCheck: p.data.selfCheck.join(","), status: "submitted", feedback: null };
  await (await collections()).projects.updateOne({ userId, projectId }, { $set: data, $setOnInsert: { _id: newId() } }, { upsert: true });
  return NextResponse.json({ ok: true });
}
