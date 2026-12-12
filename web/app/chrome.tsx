// The header and footer shared by both pages.

import Link from "next/link";

export function Logo() {
  return (
    <Link href="/" className="logo">
      <svg width="24" height="24" viewBox="0 0 24 24" aria-hidden="true">
        <circle cx="12" cy="12" r="11" fill="#0F766E" />
        <path d="M7.5 12.3l3 3 6-6.3" fill="none" stroke="#fff" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
      </svg>
      CiteSure
    </Link>
  );
}

export function Header() {
  return (
    <header className="header">
      <div className="wrap header__bar">
        <Logo />
        <nav className="nav" aria-label="Main">
          <Link href="/#how">How it works</Link>
          <Link href="/#results">Results</Link>
          <Link href="/#faq">FAQ</Link>
        </nav>
      </div>
    </header>
  );
}

const REPO = process.env.NEXT_PUBLIC_REPO_URL;

export function Footer() {
  return (
    <footer className="footer">
      <div className="wrap">
        <span>Source text: MedlinePlus, U.S. National Library of Medicine. Not affiliated with NLM.</span>
        {REPO && <a href={REPO}>Code on GitHub</a>}
      </div>
    </footer>
  );
}
