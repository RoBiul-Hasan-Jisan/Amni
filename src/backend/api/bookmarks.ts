import { NextResponse } from "next/server";
import { z } from "zod";

import { auth } from "@/backend/lib/auth";
import { collections, newId } from "@/backend/lib/db";

const bookmarkSchema = z.object({
  topicId: z.string().min(1),
  subtopicId: z.string().min(1),
});

// GET /api/bookmarks
export async function GET() {
  const session = await auth();
  if (!session?.user?.id) {
    return NextResponse.json({ bookmarks: [] });
  }

  const bookmarks = await (await collections()).bookmarks
    .find({ userId: session.user.id }, { projection: { _id: 0, topicId: 1, subtopicId: 1 } }).toArray();

  return NextResponse.json({ bookmarks });
}

// POST /api/bookmarks — toggle a bookmark on/off
export async function POST(request: Request) {
  const session = await auth();
  if (!session?.user?.id) {
    return NextResponse.json({ error: "Sign in to save bookmarks." }, { status: 401 });
  }

  const body = await request.json().catch(() => null);
  const parsed = bookmarkSchema.safeParse(body);
  if (!parsed.success) {
    return NextResponse.json({ error: "Invalid bookmark payload." }, { status: 400 });
  }

  const { topicId, subtopicId } = parsed.data;
  const userId = session.user.id;

  const { bookmarks } = await collections();
  const removed = await bookmarks.deleteOne({ userId, topicId, subtopicId });
  if (removed.deletedCount) return NextResponse.json({ bookmarked: false });

  await bookmarks.insertOne({ _id: newId(), userId, topicId, subtopicId });
  return NextResponse.json({ bookmarked: true });
}
