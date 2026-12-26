import { NextResponse } from "next/server";
import { z } from "zod";

import { auth } from "@/backend/lib/auth";
import { collections, newId } from "@/backend/lib/db";

const progressSchema = z.object({
  topicId: z.string().min(1),
  subtopicId: z.string().min(1),
  completed: z.boolean().default(true),
});

// GET /api/progress — all completed lessons for the signed-in user
export async function GET() {
  const session = await auth();
  if (!session?.user?.id) {
    return NextResponse.json({ progress: [] });
  }

  const progress = await (await collections()).progress
    .find({ userId: session.user.id, completed: true }, { projection: { _id: 0, topicId: 1, subtopicId: 1, updatedAt: 1 } })
    .toArray();

  return NextResponse.json({ progress });
}

// POST /api/progress — mark a lesson complete/incomplete
export async function POST(request: Request) {
  const session = await auth();
  if (!session?.user?.id) {
    return NextResponse.json({ error: "Sign in to save progress." }, { status: 401 });
  }

  const body = await request.json().catch(() => null);
  const parsed = progressSchema.safeParse(body);
  if (!parsed.success) {
    return NextResponse.json({ error: "Invalid progress payload." }, { status: 400 });
  }

  const { topicId, subtopicId, completed } = parsed.data;

  await (await collections()).progress.updateOne(
    { userId: session.user.id, topicId, subtopicId },
    { $set: { completed, updatedAt: new Date() }, $setOnInsert: { _id: newId() } },
    { upsert: true },
  );

  return NextResponse.json({ progress: { topicId, subtopicId, completed } });
}
