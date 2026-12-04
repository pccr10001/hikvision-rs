//! Automatic channel discovery over Hikvision TCP/8000 v99 commands.
//!
//! Queries the NVR/DVR directly for its configured and currently online analog
//! and IP channels so callers never have to guess starting channel numbers
//! (such as `33` on Hikvision NVRs) or hardcode channel counts:
//!
//! * `CMD_GET_IPPARACFG_V40` (`0x0011_0154`, 4-byte BE group index): returns
//!   analog count, digital/IP count, `dwStartDChan`, analog enable bitmask,
//!   IP camera entries (`struIPDevInfo[64]`), and stream routing
//!   (`struStreamMode[64]`).
//! * `CMD_GET_DIGITAL_CHANNEL_STATE` (`0x0011_611d`, empty body): returns live
//!   online/offline state bytes for up to 256 digital/IP channels.
//! * Graceful fallback to S2 `LoginResult` (`byChanNum` / `byStartChan` /
//!   `byIPChanNum` / `byStartDChan`) for single-channel IPCs or legacy devices
//!   that do not implement `IPPARACFG_V40`.

use crate::proto::login::LoginResult;

/// Wire command ID for `NET_DVR_GET_IPPARACFG_V40` (takes 4-byte BE group index).
pub const CMD_GET_IPPARACFG_V40: u32 = 0x0011_0154;

/// Wire command ID for `NET_DVR_GET_DIGITAL_CHANNEL_STATE` (empty body).
pub const CMD_GET_DIGITAL_CHANNEL_STATE: u32 = 0x0011_611d;

/// Expected payload size of `_INTER_IPPARACFG_V40`.
pub const IPPARACFG_V40_LEN: usize = 0x6c30;

/// Expected payload size of `_INTER_DIGITAL_CHANNEL_STATE_`.
pub const DIGITAL_CHANNEL_STATE_LEN: usize = 0x244;

const IPPARACFG_DEV_TABLE_OFF: usize = 0x1c;
const IPPARACFG_DEV_STRIDE: usize = 0xb0;
const IPPARACFG_STREAM_TABLE_OFF: usize = 0x2c1c;
const IPPARACFG_STREAM_STRIDE: usize = 0x100;
const CHANNELS_PER_GROUP: usize = 64;

/// A single camera channel discovered from an NVR/DVR/IPC.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChannelInfo {
    /// Wire channel number passed to TCP/8000 RealPlay (e.g. `1..=N` for analog
    /// or `33..=64` for NVR IP channels).
    pub channel: u32,
    /// Human-friendly 1-based channel number (`1, 2, 3, ...`) for UI display.
    pub display_index: u32,
    /// `true` for IP/digital channels, `false` for analog BNC channels.
    pub is_digital: bool,
    /// Whether this channel slot is configured/enabled on the device.
    pub enabled: bool,
    /// Whether the channel is currently online and ready to stream.
    pub online: bool,
    /// Optional IP camera IPv4 address or domain (if reported by `IPPARACFG_V40`).
    pub camera_ip: Option<String>,
    /// Display label (e.g. `"CH 1"` or `"A1"`).
    pub name: String,
}

impl ChannelInfo {
    /// Returns `true` when this channel is usable for live preview (`online` or `enabled`).
    pub const fn is_usable(&self) -> bool {
        self.online || self.enabled
    }
}

/// Parsed single group (up to 64 IP channels) of `_INTER_IPPARACFG_V40`.
#[derive(Debug, Clone)]
pub struct IpParaCfgV40Group {
    pub group_num: u32,
    pub analog_chan_num: u32,
    pub digital_chan_num: u32,
    pub start_dchan: u32,
    pub analog_enable_mask: u32,
    pub ip_devices: Vec<IpDeviceInfo>,
    pub digital_slots: Vec<DigitalSlotInfo>,
}

/// One configured IP device entry (`struIPDevInfo[i]`).
#[derive(Debug, Clone)]
pub struct IpDeviceInfo {
    pub enabled: bool,
    pub ipv4: Option<String>,
}

/// One digital/IP channel routing slot (`struStreamMode[i]`).
#[derive(Debug, Clone)]
pub struct DigitalSlotInfo {
    pub stream_mode: u8,
    pub enabled: bool,
    /// 1-based index into `ip_devices` (0 if unassigned).
    pub ip_id: u16,
    pub remote_channel: u32,
}

/// Parse one `_INTER_IPPARACFG_V40` reply body (at least `0x6c30` bytes).
pub fn parse_ipparacfg_v40(body: &[u8]) -> Option<IpParaCfgV40Group> {
    if body.len() < IPPARACFG_V40_LEN {
        return None;
    }
    let dw_size = u32::from_be_bytes([body[0], body[1], body[2], body[3]]);
    if dw_size != IPPARACFG_V40_LEN as u32 {
        return None;
    }
    let group_num = u32::from_be_bytes([body[4], body[5], body[6], body[7]]);
    let analog_chan_num = u32::from_be_bytes([body[8], body[9], body[10], body[11]]);
    let digital_chan_num = u32::from_be_bytes([body[12], body[13], body[14], body[15]]);
    let start_dchan = u32::from_be_bytes([body[16], body[17], body[18], body[19]]);
    let analog_enable_mask = u32::from_le_bytes([body[20], body[21], body[22], body[23]]);

    let mut ip_devices = Vec::with_capacity(CHANNELS_PER_GROUP);
    for i in 0..CHANNELS_PER_GROUP {
        let off = IPPARACFG_DEV_TABLE_OFF + i * IPPARACFG_DEV_STRIDE;
        let enabled = body[off] != 0;
        // `_INTER_IPDEVINFO_V31_` layout (stride 0xb0):
        // [0]=byEnable, [1]=byProType, [4..36]=sUserName[32], [36..52]=sPassword[16],
        // [52..116]=byDomain[64], [116..120]=u32 LE IPv4 (`d.c.b.a` in memory),
        // [120..136]=IPv6[16], [140..142]=wDVRPort (BE).
        let ip_bytes = &body[off + 0x74..off + 0x78];
        let ipv4 = if ip_bytes != [0, 0, 0, 0] {
            Some(format!(
                "{}.{}.{}.{}",
                ip_bytes[3], ip_bytes[2], ip_bytes[1], ip_bytes[0]
            ))
        } else {
            read_cstr(&body[off + 0x34..off + 0x74])
        };
        ip_devices.push(IpDeviceInfo { enabled, ipv4 });
    }

    let mut digital_slots = Vec::with_capacity(CHANNELS_PER_GROUP);
    for i in 0..CHANNELS_PER_GROUP {
        let off = IPPARACFG_STREAM_TABLE_OFF + i * IPPARACFG_STREAM_STRIDE;
        let stream_mode = body[off];
        let u = &body[off + 4..off + IPPARACFG_STREAM_STRIDE];
        let (enabled, ip_id, remote_channel) = match stream_mode {
            // Direct IP channel (`NET_DVR_IPCHANINFO`): [0]=byEnable, [1]=byIPID, [2]=byChannel, [3]=byIPIDHigh
            0 => {
                let en = u[0] != 0;
                let id = (u[1] as u16) | ((u[3] as u16) << 8);
                let ch = u[2] as u32;
                (en, id, ch)
            }
            // V40 direct IP channel (`NET_DVR_IPCHANINFO_V40`): [0]=byEnable, [2..4]=wIPID (BE), [4..8]=dwChannel (BE)
            6 => {
                let en = u[0] != 0;
                let id = u16::from_be_bytes([u[2], u[3]]);
                let ch = u32::from_be_bytes([u[4], u[5], u[6], u[7]]);
                (en, id, ch)
            }
            // Stream server / URL / DDNS / IPServer modes: [0] is typically `byEnable`
            _ => (u[0] != 0, 0, 0),
        };
        digital_slots.push(DigitalSlotInfo {
            stream_mode,
            enabled,
            ip_id,
            remote_channel,
        });
    }

    Some(IpParaCfgV40Group {
        group_num,
        analog_chan_num,
        digital_chan_num,
        start_dchan,
        analog_enable_mask,
        ip_devices,
        digital_slots,
    })
}

/// Parse `_INTER_DIGITAL_CHANNEL_STATE_` (`0x244` bytes) into per-channel state bytes
/// (index `i` corresponds to digital channel `start_dchan + i`, up to 256 channels).
///
/// Value `1` indicates the digital channel is currently connected/online; `0` indicates
/// offline or unconfigured.
pub fn parse_digital_channel_state(body: &[u8]) -> Option<Vec<u8>> {
    if body.len() < DIGITAL_CHANNEL_STATE_LEN {
        return None;
    }
    let dw_size = u32::from_be_bytes([body[0], body[1], body[2], body[3]]);
    if dw_size != DIGITAL_CHANNEL_STATE_LEN as u32 {
        return None;
    }
    let mut states = Vec::with_capacity(256);
    states.extend_from_slice(&body[0x44..0x84]); // channels 0..64
    states.extend_from_slice(&body[0x144..0x204]); // channels 64..256
    Some(states)
}

/// Assemble a complete [`ChannelInfo`] list from `IPPARACFG_V40` groups, optional
/// `DIGITAL_CHANNEL_STATE` live states, and the S2 [`LoginResult`].
pub fn build_channel_list(
    login: &LoginResult,
    groups: &[IpParaCfgV40Group],
    digital_states: Option<&[u8]>,
) -> Vec<ChannelInfo> {
    let mut out = Vec::new();
    let start_analog = if login.start_chan != 0 {
        login.start_chan as u32
    } else {
        1
    };

    if let Some(first) = groups.first() {
        // 1. Analog channels (if any, e.g. hybrid DVR)
        let analog_count = first.analog_chan_num.min(32);
        for i in 0..analog_count {
            let enabled = (first.analog_enable_mask & (1u32 << i)) != 0;
            let ch = start_analog + i;
            out.push(ChannelInfo {
                channel: ch,
                display_index: (out.len() as u32) + 1,
                is_digital: false,
                enabled,
                online: enabled,
                camera_ip: None,
                name: format!("CH {}", (out.len() as u32) + 1),
            });
        }

        // 2. Digital / IP channels across all queried groups
        let total_digital = first.digital_chan_num as usize;
        let start_dchan = if first.start_dchan != 0 {
            first.start_dchan
        } else {
            login.default_start_channel()
        };
        let mut digital_idx = 0usize;
        for group in groups {
            for slot in &group.digital_slots {
                if digital_idx >= total_digital {
                    break;
                }
                let local_dev = slot
                    .ip_id
                    .checked_sub(1)
                    .map(|id| (id as usize) % CHANNELS_PER_GROUP)
                    .and_then(|idx| group.ip_devices.get(idx));
                let dev_enabled = local_dev.map(|d| d.enabled).unwrap_or(false);
                let camera_ip = local_dev.and_then(|d| d.ipv4.clone());

                // A digital channel is configured when its stream slot is enabled OR linked to an enabled IP device.
                let configured = slot.enabled || (slot.ip_id != 0 && dev_enabled);
                let online = match digital_states.and_then(|st| st.get(digital_idx).copied()) {
                    Some(state_byte) => state_byte == 1,
                    None => slot.enabled,
                };
                let wire_ch = start_dchan + digital_idx as u32;
                let display_index = (out.len() as u32) + 1;
                out.push(ChannelInfo {
                    channel: wire_ch,
                    display_index,
                    is_digital: true,
                    enabled: configured,
                    online,
                    camera_ip,
                    name: format!("CH {display_index}"),
                });
                digital_idx += 1;
            }
        }
        if !out.is_empty() {
            return out;
        }
    }

    // Fallback: synthesize from S2 LoginResult (analog-only DVR, IPC, or older firmware)
    fallback_channels_from_login(login, digital_states)
}

/// Fallback channel list derived solely from the S2 [`LoginResult`] (and optional
/// `DIGITAL_CHANNEL_STATE`), used when `IPPARACFG_V40` is unsupported.
pub fn fallback_channels_from_login(
    login: &LoginResult,
    digital_states: Option<&[u8]>,
) -> Vec<ChannelInfo> {
    let mut out = Vec::new();
    let analog_num = login.analog_chan_num as u32;
    let start_analog = if login.start_chan != 0 {
        login.start_chan as u32
    } else {
        1
    };
    for i in 0..analog_num {
        let display_index = (out.len() as u32) + 1;
        out.push(ChannelInfo {
            channel: start_analog + i,
            display_index,
            is_digital: false,
            enabled: true,
            online: true,
            camera_ip: None,
            name: format!("CH {display_index}"),
        });
    }

    let ip_num = if login.ip_chan_num > 0 {
        login.ip_chan_num as u32
    } else if analog_num == 0 {
        login.inferred_channel_count().unwrap_or(1)
    } else {
        0
    };
    let start_dchan = login.default_start_channel();
    for i in 0..ip_num {
        let online = match digital_states.and_then(|st| st.get(i as usize).copied()) {
            Some(state_byte) => state_byte == 1,
            None => true,
        };
        let display_index = (out.len() as u32) + 1;
        out.push(ChannelInfo {
            channel: start_dchan + i,
            display_index,
            is_digital: true,
            enabled: online,
            online,
            camera_ip: None,
            name: format!("CH {display_index}"),
        });
    }

    // Guarantee at least 1 channel for single-channel IPCs with empty S2 metadata.
    if out.is_empty() {
        out.push(ChannelInfo {
            channel: 1,
            display_index: 1,
            is_digital: false,
            enabled: true,
            online: true,
            camera_ip: None,
            name: "CH 1".to_string(),
        });
    }
    out
}

/// Filter a discovered channel list to only usable channels (`online`), falling
/// back to `enabled` channels, and finally the full list if none reported online.
pub fn filter_usable_channels(all: &[ChannelInfo]) -> Vec<ChannelInfo> {
    let online: Vec<ChannelInfo> = all.iter().filter(|c| c.online).cloned().collect();
    if !online.is_empty() {
        return online;
    }
    let enabled: Vec<ChannelInfo> = all.iter().filter(|c| c.enabled).cloned().collect();
    if !enabled.is_empty() {
        return enabled;
    }
    all.to_vec()
}

/// Build a synthetic `_INTER_IPPARACFG_V40` wire buffer (used by `MockNvrServer` and tests).
pub fn encode_ipparacfg_v40_mock(
    start_dchan: u32,
    digital_chan_num: u32,
    online_count: u32,
    group_index: u32,
) -> Vec<u8> {
    let mut buf = vec![0u8; IPPARACFG_V40_LEN];
    let group_num = digital_chan_num.div_ceil(CHANNELS_PER_GROUP as u32).max(1);
    buf[0..4].copy_from_slice(&(IPPARACFG_V40_LEN as u32).to_be_bytes());
    buf[4..8].copy_from_slice(&group_num.to_be_bytes());
    buf[8..12].copy_from_slice(&0u32.to_be_bytes()); // analog = 0
    buf[12..16].copy_from_slice(&digital_chan_num.to_be_bytes());
    buf[16..20].copy_from_slice(&start_dchan.to_be_bytes());

    let base = (group_index as usize) * CHANNELS_PER_GROUP;
    for i in 0..CHANNELS_PER_GROUP {
        let abs = base + i;
        if abs >= digital_chan_num as usize {
            break;
        }
        let is_online = abs < online_count as usize;
        let dev_off = IPPARACFG_DEV_TABLE_OFF + i * IPPARACFG_DEV_STRIDE;
        let slot_off = IPPARACFG_STREAM_TABLE_OFF + i * IPPARACFG_STREAM_STRIDE;
        if is_online {
            buf[dev_off] = 1; // byEnable
            // Store binary IPv4 10.0.0.<n> in Hikvision wire order [d, c, b, a]
            buf[dev_off + 0x74..dev_off + 0x78]
                .copy_from_slice(&[((abs % 250) + 1) as u8, 0, 0, 10]);

            buf[slot_off] = 0; // direct IP stream mode
            buf[slot_off + 4] = 1; // byEnable
            buf[slot_off + 5] = (i + 1) as u8; // byIPID (1-based)
            buf[slot_off + 6] = 1; // byChannel
        }
    }
    buf
}

/// Build a synthetic `_INTER_DIGITAL_CHANNEL_STATE_` wire buffer (used by `MockNvrServer` and tests).
pub fn encode_digital_channel_state_mock(online_count: u32) -> Vec<u8> {
    let mut buf = vec![0u8; DIGITAL_CHANNEL_STATE_LEN];
    buf[0..4].copy_from_slice(&(DIGITAL_CHANNEL_STATE_LEN as u32).to_be_bytes());
    let n = (online_count as usize).min(256);
    for i in 0..n {
        if i < 64 {
            buf[0x44 + i] = 1;
        } else {
            buf[0x144 + (i - 64)] = 1;
        }
    }
    buf
}

fn read_cstr(bytes: &[u8]) -> Option<String> {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    if end == 0 {
        return None;
    }
    let s = String::from_utf8_lossy(&bytes[..end]).trim().to_string();
    if s.is_empty() {
        None
    } else {
        Some(s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_ipparacfg_and_digital_state_roundtrip() {
        let raw_cfg = encode_ipparacfg_v40_mock(33, 32, 18, 0);
        let grp = parse_ipparacfg_v40(&raw_cfg).expect("parse IPPARACFG_V40");
        assert_eq!(grp.group_num, 1);
        assert_eq!(grp.analog_chan_num, 0);
        assert_eq!(grp.digital_chan_num, 32);
        assert_eq!(grp.start_dchan, 33);
        assert!(grp.digital_slots[0].enabled);
        assert_eq!(grp.ip_devices[0].ipv4.as_deref(), Some("10.0.0.1"));
        assert!(!grp.digital_slots[18].enabled);

        let raw_state = encode_digital_channel_state_mock(18);
        let states = parse_digital_channel_state(&raw_state).expect("parse digital state");
        assert_eq!(states.len(), 256);
        assert_eq!(states[0], 1);
        assert_eq!(states[17], 1);
        assert_eq!(states[18], 0);

        let login = LoginResult {
            serial: "DS-7832N".into(),
            start_chan: 1,
            analog_chan_num: 0,
            start_dchan: 33,
            ip_chan_num: 32,
            ..Default::default()
        };
        let all = build_channel_list(&login, &[grp], Some(&states));
        assert_eq!(all.len(), 32);
        assert_eq!(all[0].channel, 33);
        assert_eq!(all[0].display_index, 1);
        assert!(all[0].online);
        assert!(!all[18].online);

        let usable = filter_usable_channels(&all);
        assert_eq!(usable.len(), 18);
        assert_eq!(usable[0].channel, 33);
        assert_eq!(usable[17].channel, 50);
    }

    #[test]
    fn fallback_handles_analog_and_single_channel_ipc() {
        let ipc = LoginResult {
            serial: "DS-2CD2043G2".into(),
            start_chan: 1,
            analog_chan_num: 1,
            start_dchan: 0,
            ip_chan_num: 0,
            ..Default::default()
        };
        let chs = fallback_channels_from_login(&ipc, None);
        assert_eq!(chs.len(), 1);
        assert_eq!(chs[0].channel, 1);
        assert!(!chs[0].is_digital);
    }
}
