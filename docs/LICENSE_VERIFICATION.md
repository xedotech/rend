# Offline license verification — 2026-10-04

This checks a local design-partner envelope. It does not approve release terms, provision a customer issuer, accept payment, or unlock a paid feature. The checklist item stays open.

## Envelope

A license file is seven canonical ASCII lines:

```
REND-LICENSE-V1
product=rend
licensee=<token>
features=<sorted known names>
not_before=<unix seconds>
not_after=<unix seconds>
signature=<128 lowercase hex chars>
```

The signature is Ed25519 over the first six lines, each ending in a newline. Known features are `boost`, `genperf`, `local-ai`, and `proof`. The issuer secret is not in the repository or the binary.

## Trust and revocation

The public key is a regular file of exactly 32 bytes at `REND_LICENSE_TRUST` or `<config>/issuer.pub`. A missing key leaves a stored license `UNVERIFIED`. A symlink or any other key length is `TRUST_ERROR`. `rend license import` only stores a canonical envelope.

`REND_LICENSE_REVOCATIONS` or `<config>/revocations.txt` may list `sig:<hex>` or `licensee:<token>`. A missing file revokes nothing. A malformed file fails closed with `REVOCATION_ERROR`.

`Report::grants_entitlement` is true only for `VERIFIED`, which also requires the clock to be inside the inclusive window. The desktop app shows that status and does not gate preview chat or Proof on it.

## Tests

`cargo test -p rend-core --lib license` covers a valid window, expiry, a missing trust anchor, a tampered licensee, a different verifying key, an unknown feature, signature and licensee revocation, a malformed revocation list, and a symlinked trust file. Rust 1.99.0. No customer key was created.
