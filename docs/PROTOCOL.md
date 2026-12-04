# Hikvision TCP/8000 private protocol — clean-room notes

Everything in this file was derived **only from wire observation** of the vendor
`HCNetSDK.dll` running against a real device (`DS-7832N-Z2/X(B)`, `V4.81.000`),
plus black-box probing of the device itself.  No vendor binary is linked by this
crate and none is needed at runtime.

## 1. Framing

Every record is `u32 BE length` followed by that many bytes (header included).

Two header shapes are used.

### Request header (32 bytes) — login (`cmd = 0x0105`)

| offset | size | value | notes |
|---|---|---|---|
| 0 | 4 | total length | big endian |
| 4 | 4 | session | little endian, client picks `0x5a` |
| 8 | 4 | 0 | |
| 12 | 4 | `0x00000100` | little endian |
| 16 | 2 | command | little endian, `0x0105` = login |
| 18 | 2 | `0x4b3d` | framing magic, little endian |
| 20 | 4 | `0x00000101` | big endian |
| 24 | 4 | `0x0100007f` | constant on every capture |
| 28 | 4 | `0x03547fc8` | constant, *written little endian* (`c8 7f 54 03`) |
| 32 | .. | body | |

The login body starts with the marker `bc 20 6f 00`.

### Reply header (16 bytes)

| offset | size | meaning |
|---|---|---|
| 0 | 4 | total length |
| 4 | 4 | session id (device chosen; `0` on magicless error replies) |
| 8 | 4 | status word: `1` = ok, `3` = wrong username/password, `0x99` = account locked, `0x01000063` = S1 challenge |
| 12 | 2 | command echo (`0x0000` on magicless error replies) |
| 14 | 2 | `0x4b3d` (or `0x0000` on magicless error replies) |

> **Magicless login-failure replies**: Modern Hikvision firmware returns a 108-byte
> (`16B` header + `92B` body) reply with `[12..16] == 00 00 00 00` (no `0x4b3d` magic)
> on authentication failure (`status = 3`, e.g. `00 00 00 6c 00 00 00 00 00 00 00 03 00 00 00 00`)
> or lockout (`status = 0x99`). When `body[0x56] & 0x04 != 0`, `body[0x57]` holds the
> remaining login attempts (`byRetryLoginTime`) and `body[0x58..0x5c]` holds the
> remaining lockout duration in seconds (`dwSurPlusLockTime`).

## 2. Login handshake

```
C1  hdr32 | bc 20 6f 00 | username[32] | 00[16] | rsa_pub_der[140]
S1  hdr16 | rsa_pkcs1v15(rsa_pub, random_hex32)[128] | salt_hex[64]
C2  hdr32 | bc 20 6f 00 | user_code[16] | 00[16] | password_proof[16]
S2  hdr16 | token[4] | serial + device info ...
```

* The **public key must be the 140-byte PKCS#1 `RSAPublicKey` DER**
  (`30 81 89 02 81 81 00 … 02 03 01 00 01`).  A full `SubjectPublicKeyInfo`
  (162 bytes) is rejected by the device with status `0x0e`.
* `random_hex32` is 32 ASCII hex characters (16 bytes of entropy) chosen by the
  device.  The SDK generates a 1024-bit RSA key pair per login and decrypts it.
* `salt_hex` is 64 ASCII hex characters and is **per user** — it changes with the
  username, not with the password, and it is handed out **before any credential
  is presented**.
### 2.1 Credential blocks (solved)

Both blocks are two-stage MD5 with byte-constant salts, keyed by the session
random `R`:

```text
SALT_A = 0x36 * 64          SALT_B = 0x5c * 64

A' = (R || 0x00 padding to 64 bytes) XOR SALT_A
B' = (R || 0x00 padding to 64 bytes) XOR SALT_B

payload = hex_ascii( SHA-256( username || salt || password ) )      (64 chars)

Y1 = MD5( B' || MD5( A' || username ) )
Y2 = MD5( B' || MD5( A' || payload  ) )
```

Because `R` participates, both blocks change on every login.  The same
construction with an all-zero `R` reproduces the plain-salt value
(`6a423c49…` for `admin`).

## 3. Command packets (v99 / `0x63`)

Post-login commands (preview, PTZ, file search, preview keepalive) are sent on a
fresh TCP/8000 connection with a 32-byte v99 header:

| offset | size | meaning |
|---|---|---|
| 0 | 4 | total packet length (`32 + body_len`), big endian |
| 4 | 4 | `[0x63, 0x00, 0x00, 0x00]` (protocol version 99) |
| 8 | 4 | v99 command checksum (big endian, see §3.1) |
| 12 | 4 | command id, big endian (`0x00030000` preview TCP, `0x00030006` preview heartbeat, `0x00030200` PTZ, `0x00111040` search) |
| 16 | 4 | client IPv4 marker (`01 00 00 7f`) |
| 20 | 4 | `user_id` / session token (`S2.body[0..4]`, big endian) |
| 24 | 6 | client MAC (`c8 7f 54 03 bc 20`) |
| 30 | 2 | reserved (`00 00`) |

For TCP real-time preview (`cmd = 0x00030000`), the 12-byte body (44 bytes total) is:

| offset | size | meaning |
|---|---|---|
| 32 | 4 | channel number, big endian (IP channels start at `S2.body[70]`, usually `33`) |
| 36 | 4 | stream type, big endian (`0` = main stream, `1` = sub stream, `2` = third stream) |
| 40 | 4 | `00 00 04 01` |

During an active TCP preview session, sending an empty-body v99 heartbeat packet
(`cmd = 0x00030006`, 32 bytes) every ~10 seconds on the media TCP socket keeps
the stream alive indefinitely.

### 3.1 v99 command header checksum (`[8..12]`, solved)

Implemented cleanly in `crates/hik-rs/src/proto/checksum.rs`. Modern firmware
rejects commands with status `0x97` (`151`, `NET_DVR_INVALID_COMMUNICATION`) if
header `[8..12]` does not validate:

```text
user_id    = u32_be(S2.body[0..4])
s1_session = S1.header.session          (device base clock tick)
s2_session = S2.header.session          (login session nonce)
key        = R[0..16]                   (first 16 ASCII bytes of RSA-decrypted S1 random)
tick       = s1_session + elapsed_secs  (wrapping u32)

val = (mac[0] & user_id)
    + (mac[1] & (user_id >> 5))
    + (mac[2] & (user_id >> 10))
    + (mac[3] & (user_id >> 15))
    + (mac[4] & (user_id >> 20))
    + (mac[5] & (user_id >> 25))
    + (cmd * 2)
    + s2_session                         (all wrapping u32)

block      = [val.to_le_bytes(), 0u8; 12]
enc        = AES128_ECB_4_ROUNDS(key, block)   (standard FIPS-197 AES-128, Nr = 4)
folded[i]  = enc[i] ^ enc[i+4] ^ enc[i+8] ^ enc[i+12]   for i in 0..4
checksum   = u32_le(folded) + tick                      (wrapping u32)
hdr[8..12] = checksum.to_be_bytes()
```

Note also that `S1.header.status` carries `0x0100_0063` (top bit `0x01` flags the
trailing 64-byte salt) and `S2.body[0..4]` equals
`s1_session + 5 * ((mac[0]&0xf0)+(mac[1]&1)+(mac[2]&0xf2)+(mac[3]&3)+(mac[4]&0xf4)+(mac[5]&5))`.

### 3.2 Automatic channel discovery (`0x0011_0154` & `0x0011_611d`)

Callers do not need to guess starting channel numbers (`33` vs `1`) or channel
counts. Implemented in `crates/hik-rs/src/proto/channels.rs` and exposed via
`NvrSession::discover_channels()` / `NvrSession::usable_channels()`:

* **`0x0011_0154` (`NET_DVR_GET_IPPARACFG_V40`)**, 4-byte BE group index (`0`, `1`, …):
  returns `0x6c30` bytes (AES-128-ECB 10-round encrypted with `R[0..16]` when
  reply header flags have `0x0100_0000` set) containing `dwGroupNum`,
  `dwAChanNum`, `dwDChanNum`, `dwStartDChan`, `byAnalogChanEnable`,
  `struIPDevInfo[64]` (stride `0xb0`, binary LE IPv4 at `+0x74..+0x78`), and
  `struStreamMode[64]` (stride `0x100`, mode `0`/`6` with `byEnable` & `ip_id`).
* **`0x0011_611d` (`NET_DVR_GET_DIGITAL_CHANNEL_STATE`)**, empty body:
  returns `0x244` plaintext bytes with live per-channel online bytes at
  `[0x44..0x84]` (channels 0..63) and `[0x144..0x204]` (channels 64..255).
* If a device (e.g. single-channel IPC or legacy DVR) does not implement
  `IPPARACFG_V40`, discovery falls back to S2 `byChanNum` (`body[53]`),
  `byStartChan` (`body[54]`), `byStartDChan` (`body[70]`), and `byIPChanNum`
  (`body[78]`).

## 4. Media stream (preview **and** playback share this format)

One media-header record first:

```
u32 BE 64 | u32 BE 0x34e | u32 BE 1 | u32 BE 0 | u32 BE 40 | "IMKH" + info[36]
```

then data chunks:

```
u8 0x03 | u8 0x00 | u16 LE chunk length (includes these 4 bytes) | RTP packet
```

The RTP stream multiplexes multiple payload types under the same SSRC (`0x55667788`):

* **`payload_type = 96`**: elementary H.264 / H.265 video NAL units (90 kHz clock):
  * H.265: RFC 7798, fragmentation unit type `49`, aggregation type `48` (note: Hikvision firmware writes `nal_type << 1` in FU continuation headers, so depacketizers must check only the S/E bits after the start packet)
  * H.264: RFC 6184, FU-A type `28`, STAP-A type `24`
* **`payload_type = 8` / `0` / `97` / `104`**: audio (e.g. G.711 A-law `pt=8`, independent 8 kHz clock with `marker=true`)
* **`payload_type = 112`**: private smart-event / metadata chunks (often 0-length with `marker=true`)

Video depacketizers and codec sniffers **must** filter on `payload_type == 96`;
otherwise interleaved audio/metadata packets will disrupt fragmented keyframes
or cause false codec detection.

The video is **not encrypted**. Verified end-to-end on a live `DS-7832N-Z2/X(B)`
with pure Rust + native Windows Media Foundation (`hik-mft`, zero `ffmpeg`):
main stream (`2304x1296` H.265) and 16 simultaneous sub-streams (`640x360` H.265
@ ~25 fps across channels 33..48, 16/16 hardware D3D11, 0 errors).

## 5. File search, recording span, playback & clip download

All playback/search commands use the standard 32-byte v99 (`0x63`) header on a dedicated TCP/8000 connection:

* **Device time (`cmd = 0x0002_0500`, `NET_DVR_GET_TIMECFG`)**: empty body -> 40-byte reply (`16B` header + `6 × u32 BE` `[year, month, day, hour, minute, second]`).
* **Recording time span (`cmd = 0x0011_6107`, `NET_DVR_InquiryRecordTimeSpan`)**: 72-byte body (`channel u32 BE`, `68u32 BE`, 64 zero bytes) -> 104-byte reply (`16B` header + `88u32 BE` + `begin[24B]` + `end[24B]`).
* **Record search (`cmd = 0x0011_1040`, `NET_DVR_FindFile_V40`)**: 148-byte body (`channel u32 BE`, `0xff` file type, `0xff` lock filter, `0` use_card, 20 zero bytes, `start[24B]`, `end[24B]`, 64 zero bytes).
  * Device sends a 16-byte ACK (`status = 1`), then framed records (`u32 BE len | u32 BE code | body`):
    * `code = 0x0000_0019` (`len = 8`): searching (keep reading)
    * `code = 0x0000_001b` (`len = 12 + count * 80`): batch of `count` 80-byte entries (`file_name[32]`, `start_epoch u32 BE`, `end_epoch u32 BE`, `size_bytes u32 BE`, `file_type u8`, `locked u8`, padding)
    * `code = 0x0000_001a` (`len = 8`): end of search
* **Playback & download by time (`cmd = 0x0003_0102` + `cmd = 0x0003_0103`)**:
  * Send `0x0003_0102` (96 bytes: `32B` v99 header + `channel u32 BE` + `start[24B]` + `end[24B]` + `[0, is_download, 0, 0]` + `[0; 8]`), read 44-byte ACK (`status = 1`), then send `0x0003_0103` (36 bytes: `32B` v99 header + `0u32 BE`, `PLAYSTART`).
  * Device streams framed records (`u32 BE len | u32 BE type | payload`):
    * `0x0000_005d` (`len = 16`): total clip size hint (`u32 BE` at `[8..12]`)
    * `0x0000_0013` (`len = 64`): `IMKH` 40-byte media header (`[24..64]`)
    * `0x0000_0014`: **MPEG-2 Program Stream** (`0x000001BA` pack headers, `0x000001BC` PSM mapping `0x1b`=H.264 / `0x24`=H.265 / `0x90`=G.711A / `0x91`=G.711U / `0x0f`=AAC, `0x000001E0` Annex-B video PES with 90 kHz PTS, `0x000001C0` audio PES)
    * `0x0000_0015` (`len = 8`): end-of-stream (`EOF`)

## 6. PTZ capability, movement & presets

* **Capability query (`cmd = 0x0001_1000`, `NET_DVR_GetDeviceAbility`)**:
  body = `0x0000_0011u32 BE` (`DEVICE_ABILITY_INFO`) + UTF-8 XML `<PTZAbility version='2.0'><channelNO>{channel}</channelNO></PTZAbility>`.
  Reply (`status = 1`) carries `<PTZAbility>` XML (fixed cameras return `<presetNum min="0" max="0"/>` and `<Support3DPTZ>false</Support3DPTZ>`; PTZ/varifocal cameras advertise presets, 3D PTZ, speed, zoom, focus, or pan/tilt tags).
  Fallback probes: `0x0003_0292` (`NET_DVR_GET_PTZPOS`, 4B channel BE), `0x0011_0070` (`NET_DVR_GET_DECODERCFG_V30`, 4B channel BE), and `0x0011_7000` (`NET_DVR_STDXMLConfig`, `GET /ISAPI/PTZCtrl/channels/{idx}/capabilities`). Non-PTZ channels answer wire `status = 0x0d` (`13`).
* **PTZ control (`cmd = 0x0003_0200`)**: 8-byte body `channel u32 BE | value i32 BE` (`start = cmd`, `stop = -(cmd + 1)`).
* **PTZ control with speed (`cmd = 0x0003_0203`)**: 12-byte body `channel u32 BE | value i32 BE | speed u32 BE` (`speed` in `1..=7`).
  * Command codes: `11` zoom in, `12` zoom out, `13` focus near, `14` focus far, `15` iris open, `16` iris close, `21` tilt up, `22` tilt down, `23` pan left, `24` pan right, `25` up-left, `26` up-right, `27` down-left, `28` down-right, `29` auto pan.
* **PTZ preset (`cmd = 0x0003_0200`)**: 12-byte body `channel u32 BE | action u32 BE | preset_index u32 BE` (`8` = `SET_PRESET`, `9` = `CLE_PRESET`, `39` = `GOTO_PRESET`).
