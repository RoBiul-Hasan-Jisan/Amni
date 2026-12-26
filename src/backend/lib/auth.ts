import NextAuth from "next-auth";
import Credentials from "next-auth/providers/credentials";
import { firebaseAuth } from "@/backend/lib/firebase-admin";

import { collections, newId } from "@/backend/lib/db";

export const { handlers, auth, signIn, signOut } = NextAuth({
  session: { strategy: "jwt" }, // Firebase checks identity, this cookie keeps the session
  pages: {
    signIn: "/sign-in",
  },
  providers: [
    Credentials({
      credentials: { idToken: {} },
      async authorize(credentials) {
        const idToken = credentials?.idToken;
        if (typeof idToken !== "string") return null;
        const t = await firebaseAuth().verifyIdToken(idToken, true).catch(() => null);
        if (!t?.email) return null;

        const { users } = await collections();
        const user = await users.findOneAndUpdate(
          { firebaseUid: t.uid },
          { $set: { email: t.email }, $setOnInsert: { _id: newId(), name: t.name ?? null, image: t.picture ?? null } },
          { upsert: true, returnDocument: "after" },
        );
        if (!user) return null;
        return { id: user._id, email: user.email, name: user.name, image: user.image };
      },
    }),
  ],
  callbacks: {
    async jwt({ token, user }) {
      if (user) token.id = user.id;
      return token;
    },
    async session({ session, token }) {
      if (session.user && token.id) {
        session.user.id = token.id as string;
      }
      return session;
    },
  },
});
