# Standalone Biometric Sensors — Spec & Threshold Reference

The 7 sensors from the original list of 11 that perform **capture, matching and the
accept/reject decision entirely on-device**, with no host matcher involved.

Compiled September 2026.

## Verdict on threshold control

**None of the 7 accepts an explicit numeric threshold.** All expose discrete levels only.
Two partial cases are noted per-entry (Suprema, Grow).

| Module | Threshold control | Returns match score? | Modality |
|---|---|---|---|
| Suprema SFM Slim | Levels denominated in FAR, per-user | No | Fingerprint (optical) |
| Grow R307 / AS608 | Levels 1–5, unlabeled | **Yes** | Fingerprint (optical) |
| Grow R503 | Levels 1–5, unlabeled | **Yes** | Fingerprint (capacitive) |
| DFRobot ID809 | Levels 1–5, unlabeled | No | Fingerprint (capacitive) |
| RealSense ID F450/F455 | 3 buckets, shrinking | No | Face |
| FPC BM-Lite | None exposed | No | Fingerprint (capacitive) |
| IriShield MK2120U | None documented | No | Iris |

**Excluded from this list (not standalone):** HID DigitalPersona 4500 and SecuGen Hamster
Pro 20 (capture-only, host matcher), Fujitsu PalmSecure F-Pro+ (host Authentication
Library — Fujitsu's datasheet states the sensor does not authenticate by itself), and
DFRobot SEN0626 (face detection only, no matcher).

---

## 1. Suprema SFM Slim — optical fingerprint OEM module

**Best threshold control of the seven.**

| | |
|---|---|
| Type | Optical, standalone OEM module |
| Platen | 16.5 x 21.0 mm (exceeds FAP20 minimum of 15.2 x 20.3 mm) |
| Height | 13.5 mm |
| CPU | 1.0 GHz |
| Throughput | 5,000 template matches/sec |
| Capacity | Up to 22,000 templates |
| Interface | UART and USB |
| Security | 256-bit AES template encryption, private key in dedicated memory |
| Certifications | FAP20, FBI PIV, FBI Mobile ID, MINEX-certified algorithm |
| Liveness | Live Finger Detection vs clay, rubber, silicone, glue, paper, film |
| Features | Conformance Decision Engine pre-analysis for wet/dry fingers |
| SDKs | Android, Linux, Windows |
| Availability | Quote-based, not stocked by catalog distributors |

**Threshold:** `UF_SetSecurityLevel` / `UF_GetSecurityLevel`. Two advantages over the other
modules: levels are set **per user**, not globally (so privileged accounts can run
stricter), and levels are **denominated in actual FAR values** rather than unlabeled
notches — the protocol manual notes that since firmware V1.3 the minimum security level on
the SFM3000/3500 series changed to 1/10,000. Still a fixed menu, but a menu with real
numbers on it. No match score is returned.

Exact level set for the Slim specifically is not public — FAE conversation required.
Suprema also does OEM firmware customization, which is the realistic route to a custom
threshold on a sealed module.

Source: https://www.supremainc.com/embedded-modules/en/modules/sfm-slim.asp
API spec: https://sfm.supremainc.com/documents/API_Specification/
Protocol manual: https://sfm.supremainc.com/documents/UF_Protocol_Manual/

---

## 2. Grow R307 / AS608 — optical fingerprint

**Only module offering a genuine numeric-threshold workaround.**

| | |
|---|---|
| Type | Optical, onboard DSP |
| Resolution | 500 DPI, 640x480 sensor image |
| Interface | TTL UART, (9600 x N) bps, N=1-12, default 57600 |
| Supply | 3.0-3.6 V, 30-60 mA |
| Storage | 200 templates |
| Speed | <0.4 s image processing, <300 ms search, <100 ms power-on delay |
| Accuracy | FRR <1%, FAR <0.001% (self-reported, untested) |
| Environment | -20 to 60 C, <90% RH |
| Liveness | None |
| Price | ~$10-15 |

**Threshold:** security level 1–5 via `SetSysPara` (parameter 5), read back with
`ReadSysPara`. Level 1 = highest FAR / lowest FRR; level 5 = the reverse.

**Workaround for a numeric threshold:** Match and Search responses carry a matching score
alongside the verdict. Set the module to level 1 (most permissive), let it accept, read the
returned score, and apply your own comparison host-side:

```
if (score >= YOUR_NUMBER) accept;
```

Two limits: **one-directional** — you can only tighten beyond level 1, never loosen,
because anything the module rejects never reaches you with a usable score. And the decision
has now moved to your host, which surrenders the standalone property.

Source: https://cdn-learn.adafruit.com/downloads/pdf/adafruit-optical-fingerprint-sensor.pdf
Product: https://www.adafruit.com/product/751

---

## 3. Grow R503 — capacitive fingerprint

Same protocol family and same workaround as the R307; capacitive sensor, better packaging.

| | |
|---|---|
| Type | Capacitive |
| Resolution | 508 DPI, 192x192 sensing array |
| Interface | TTL UART, (9600 x N) bps, default 57600 |
| Supply | 3.3 V, 20 mA active / ~2 uA touch standby |
| Storage | 200 templates |
| Speed | <0.2 s scan, <0.3 s verify |
| Accuracy | FRR <=1%, FAR <=0.001% (self-reported, untested) |
| Matching | 1:1 and 1:N |
| Environment | -20 to 60 C, 10-85% RH, 15 kV ESD |
| Mechanical | 28 mm OD / 23.5 mm ID, 15.5 mm height, bi-color LED ring |
| Durability | Rated 1M abrasion cycles |
| Liveness | None |

**Threshold:** 5 security grades via `SetSysPara`, readable via `ReadSysPara`. Match score
returned — same host-side tightening workaround as the R307.

**Watch out:** supports self-learning (template updated on successful match). With it on,
your threshold stays constant but the template drifts, so the effective operating point
moves over the deployment's life with no config change. Disable for a stable, auditable FAR.

Source: https://cdn-shop.adafruit.com/product-files/4651/4651_R503+fingerprint+module+user+manual.pdf
Product: https://www.adafruit.com/product/4651

---

## 4. DFRobot ID809 (SEN0348 / SEN0359) — capacitive fingerprint

| | |
|---|---|
| Type | Capacitive, ID809 processor + IDfinger6.0 algorithm |
| Resolution | 508 DPI |
| Interface | UART (SEN0348) / I2C Gravity (SEN0359) |
| Supply | 3.3-5 V |
| Storage | 80 templates |
| Speed | ~300-400 ms verification |
| Features | 360-degree angle recognition, breathing LED ring |
| Liveness | None |

**Threshold:** `setSecurityLevel(1-5)` and `getSecurityLevel()` in the Arduino library — you
can set it and read it back. But `search()` and `verify()` return only a matched ID or 0.
**No score.** You can move the line; you cannot see how close anything came to it, which
rules out ROC characterization or drift monitoring.

Also exposes `setSelfLearn` — same template-drift caveat as the R503.

Source: https://wiki.dfrobot.com/sen0348/
Library: https://github.com/DFRobot/DFRobot_ID809
Product: https://www.dfrobot.com/product-2051.html

---

## 5. RealSense ID F450 / F455 — face authentication

| | |
|---|---|
| Type | Active IR stereo depth + dedicated neural network |
| FOV | 56 x 78 degrees |
| Speed | Sub-second authentication |
| FAR | 1:1,000,000 |
| Spoof acceptance | <0.1% |
| True acceptance | 99.76% |
| Capacity | Up to 500 faces on-device |
| Encryption | AES-256 |
| Interface | USB 2.0 Type-C |
| Working range | 0.3-1.0 m; users 120-190 cm tall at 55 cm |
| Mounting | 1/4"-20 UNC, two M4, tripod |
| Liveness | Anti-spoofing vs photos, video, high-quality 3D masks |
| SDK | Open source |

F450 = embeddable module (landscape only, 0 or 180 degrees; portrait unsupported).
F455 = enclosed USB peripheral containing the F450.

**Threshold:** `SecurityLevel` (High / Medium / Low) in `DeviceConfig`. Three buckets, no
score returned.

**Regression warning:** `MatcherConfidenceLevel` — the second, finer threshold control —
was **removed** in a recent SDK release, stripped from device configuration, the C++ API
and all language wrappers. Applications referencing it must drop the field. Do not design
against it.

**Deployment footgun:** `AlgoFlow` defaults to `FaceDetectionOnly`, which runs neither
recognition nor anti-spoofing. Set it to `All` explicitly or you ship a device that detects
faces and authenticates nobody.

**Commercial:** business moved off Intel to realsenseai.com, and the anti-spoofing +
facial authentication software requires an **active subscription ordered separately from
the hardware**.

Source: https://realsenseai.com/wp-content/uploads/2025/12/RealSense_ID_F45X-Datasheet-Dec-2025.pdf
Product: https://www.realsenseai.com/products/realsense-id/

---

## 6. FPC BM-Lite (SafeTouch) — capacitive fingerprint

| | |
|---|---|
| Type | Capacitive, embedded processor with local match engine |
| Interface | SPI and UART (auto-detected; not usable simultaneously) |
| Storage | Up to 50 templates, on-module |
| Connector | 10-pin 0.5 mm pitch FFC |
| Features | Wake-on-touch, low current draw for battery designs |
| Liveness | Anti-spoofing algorithms embedded |
| Durability | Coating rated >=15 kV ESD; waterproof; resistant to water, carbonated drinks, coffee, oil, petrol, soap, artificial sweat, orange juice |
| Licensing | Royalty-free, no separate software license |

**Threshold:** no security-level command found in the public command reference. `identify`
returns a match result and template ID — verdict only, no score, no exposed threshold.
Treat as fixed in firmware unless an FPC FAE says otherwise.

Dev kit available (module + FPC5832 FTDI USB adapter + FPC5924 breakout + flex cable).

Source: https://www.mouser.com/datasheet/2/1147/Fingerprint_SPC26627_3_BM_LITE_Safetouch_product_s-3359761.pdf
Product: https://www.fpc.com/products/fingerprints/fingerprint-systems/bm-lite/

---

## 7. IriTech IriShield USB MK2120U / MK2120UL — iris

| | |
|---|---|
| Type | Single-eye iris capture, auto-capture |
| Illumination | Infrared LED, works indoors and outdoors |
| Image standard | ISO/IEC 19794-6 compliant |
| Interface | USB (UART on module variant), bus-powered |
| Security | Per-device 2048-bit RSA key generated on-board; tamper-proof |
| On-board | Iris capture, recognition, key generation, encryption, digital signature |
| OS support | Android, Windows, WinCE, Linux, eLinux, Mac, proprietary/non-OS |
| Certification | STQC certified (UIDAI/Aadhaar authentication) |

**Threshold:** not publicly documented. All matching happens on-board and the SDK
documentation is behind a developer account. No score exposure confirmed. Treat as fixed
until IriTech says otherwise.

Packages: encased device, OEM module (MO 2120), chip + camera set.

Source: https://iritech.com/wp-content/uploads/2022/03/IriShield-MK-2120UL-Brochure.pdf
Product: https://store.fulcrumbiometrics.com/products/irishield-usb-mk-2120u-iris-scanner

---

## Cross-cutting notes

**Discrete levels are not numbers.** Except Suprema, none of these vendors publishes
FAR/FRR per security level. "Level 3" is an unlabeled notch. The headline FAR on each
datasheet was measured at one unstated setting.

**Self-reported accuracy.** FAR/FRR for the Grow modules and the ID809 are vendor claims
with no independent testing. Not comparable to the FBI/MINEX-certified Suprema figures.

**Template adaptation moves the operating point.** Where self-learning is available
(R503, ID809, and RealSense ID's adaptation), a fixed threshold still yields a drifting
effective FAR. Disable it if you need an auditable operating point.

**The structural trade-off.** Explicit numeric thresholds and on-board decision-making are
mutually exclusive across every device surveyed. Vendors who seal the matcher also seal the
score scale, because exposing the internal scale would both reveal proprietary algorithm
detail and allow configurations where the published FAR no longer holds. If a specific
number is a hard requirement: accept a host matcher, or negotiate OEM firmware
customization with Suprema or FPC.
