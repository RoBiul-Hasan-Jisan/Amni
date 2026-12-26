import Image from "next/image";
import Link from "next/link";

export function Logo({ size = 38 }: { size?: number }) {
  return (
    <Link href="/" className="inline-flex items-center gap-2.5">
      <Image src="/brand/logo.webp" alt="" width={size} height={size} priority style={{ borderRadius: size * 0.23 }} />
      <span className="font-display text-2xl font-extrabold text-primary">Amni</span>
    </Link>
  );
}
