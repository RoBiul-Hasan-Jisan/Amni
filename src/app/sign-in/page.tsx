"use client";

import * as React from "react";
import { Suspense } from "react";
import Link from "next/link";
import { useRouter, useSearchParams } from "next/navigation";
<<<<<<< HEAD:src/app/sign-in/page.tsx
import { emailSignIn, resetPassword } from "@/frontend/lib/firebase-client";
import { Loader2 } from "lucide-react";

import { AuthFrame } from "@/frontend/components/study/auth-frame";
import { Button } from "@/frontend/components/ui/button";
import { Input } from "@/frontend/components/ui/input";
import { Label } from "@/frontend/components/ui/label";
=======
import { signIn } from "next-auth/react";
import { Loader2 } from "lucide-react";

import { AuthFrame } from "@/components/study/auth-frame";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
>>>>>>> 385e01564d52ed49a9f5b4e16f07c5e185c050d9:F/src/app/sign-in/page.tsx

export default function SignInPage() {
  return (
    <Suspense fallback={null}>
      <SignInForm />
    </Suspense>
  );
}

function SignInForm() {
  const router = useRouter();
  const searchParams = useSearchParams();
  const callbackUrl = searchParams.get("callbackUrl") || "/dashboard";

  const [email, setEmail] = React.useState("");
  const [password, setPassword] = React.useState("");
  const [error, setError] = React.useState<string | null>(null);
  const [loading, setLoading] = React.useState(false);

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    setError(null);
    setLoading(true);

    const res = await emailSignIn(email, password);

    setLoading(false);

    if (res.error) {
      setError(res.error);
      return;
    }

    router.push(callbackUrl);
    router.refresh();
  }

  return (
    <AuthFrame pose="wave" greeting="Welcome back, I kept your place">
      <h1 className="font-[family-name:var(--font-space-grotesk)] text-2xl font-semibold text-foreground">
        Sign in
      </h1>
      <p className="mt-1 text-sm text-muted-foreground">
        Pick up your progress where you left off.
      </p>

      <form onSubmit={handleSubmit} className="mt-8 space-y-5">
        <div className="space-y-2">
          <Label htmlFor="email">Email</Label>
          <Input
            id="email"
            type="email"
            required
            value={email}
            onChange={(e) => setEmail(e.target.value)}
            placeholder="you@example.com"
          />
        </div>

        <div className="space-y-2">
          <Label htmlFor="password">Password</Label>
          <Input
            id="password"
            type="password"
            required
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            placeholder="••••••••"
          />
        </div>

        <button type="button" className="text-sm text-primary hover:underline" onClick={async () => setError(await resetPassword(email))}>
          Forgot password?
        </button>

        {error && (
          <p className="rounded-md border border-destructive/30 bg-destructive/10 px-3 py-2 text-sm text-destructive">
            {error}
          </p>
        )}

        <Button type="submit" className="w-full" disabled={loading}>
          {loading && <Loader2 className="mr-2 h-4 w-4 animate-spin" />}
          Sign in
        </Button>
      </form>

      <p className="mt-6 text-sm text-muted-foreground">
        Don&apos;t have an account?{" "}
        <Link href="/sign-up" className="text-primary hover:underline">
          Create one
        </Link>
      </p>
    </AuthFrame>
  );
}