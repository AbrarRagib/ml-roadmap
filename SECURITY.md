# Security Policy

## Supported Versions

This is an educational repository. Security fixes are applied to the latest
version on the `main` branch.

| Version | Supported |
| ------- | --------- |
| latest (`main`) | ✅ |
| older tags | ❌ |

## Reporting a Vulnerability

If you discover a security issue — for example, an unsafe example that could
execute untrusted code, a dependency with a known CVE, or a data-handling flaw
in a sample project — please **do not open a public issue**.

Instead:

1. Open a [GitHub Security Advisory](https://docs.github.com/en/code-security/security-advisories)
   (Security tab → *Report a vulnerability*), **or**
2. Contact the maintainers privately.

Please include:

- A description of the vulnerability and its impact.
- Steps to reproduce.
- Any suggested fix, if you have one.

We aim to acknowledge reports within **72 hours** and to provide a remediation
plan within **7 days**.

## Scope

Because this repository is a learning resource, the most relevant risks are:

- **Dependency vulnerabilities** — we keep `requirements.txt` reasonably current.
- **Unsafe code patterns in examples** — examples should never encourage
  disabling TLS verification, hard-coding secrets, or `eval`-ing untrusted input.

Thank you for helping keep the community safe.
