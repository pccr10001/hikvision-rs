//! Hikvision TCP/8000 PTZ capability detection and control.
//!
//! Wire commands verified against real Hikvision firmware over v99 (`0x63`):
//!
//! * **Capability query (`0x0001_1000`, `DEVICE_ABILITY_INFO = 0x011`)**:
//!   body = `0x0000_0011u32 BE | "<PTZAbility version='2.0'><channelNO>{ch}</channelNO></PTZAbility>"`.
//!   Reply returns UTF-8 XML describing presets, 3D PTZ, pan/tilt, zoom/focus/iris, and speed.
//! * **Position probe (`0x0003_0292`, `NET_DVR_GET_PTZPOS`)** and **decoder config probe
//!   (`0x0011_0070`, `NET_DVR_GET_DECODERCFG_V30`)**:
//!   body = `channel u32 BE`. Non-PTZ channels reply with status `0x0d` (`NET_DVR_NOSUPPORT`).
//! * **STD XML fallback (`0x0011_7000`, `NET_DVR_STDXMLConfig`)**:
//!   `GET /ISAPI/PTZCtrl/channels/{idx}/capabilities`.
//! * **PTZ control (`0x0003_0200`)**:
//!   8-byte body `channel u32 BE | value i32 BE` (`start = cmd`, `stop = -(cmd + 1)`).
//! * **PTZ control with speed (`0x0003_0203`)**:
//!   12-byte body `channel u32 BE | value i32 BE | speed u32 BE` (`speed` in `1..=7`).
//! * **PTZ preset (`0x0003_0200`)**:
//!   12-byte body `channel u32 BE | action u32 BE | preset_index u32 BE`
//!   (`8 = SET_PRESET`, `9 = CLE_PRESET`, `39 = GOTO_PRESET`).

/// v99 (`0x63`) command id for `NET_DVR_GetDeviceAbility`.
pub const CMD_GET_DEVICE_ABILITY: u32 = 0x0001_1000;
/// `DEVICE_ABILITY_INFO` ability type word passed at `[0..4]` of `CMD_GET_DEVICE_ABILITY`.
pub const DEVICE_ABILITY_INFO: u32 = 0x0000_0011;
/// v99 (`0x63`) command id for PTZ control (8B body) and PTZ preset (12B body).
pub const CMD_PTZ: u32 = 0x0003_0200;
/// v99 (`0x63`) command id for PTZ control with speed (`1..=7`, 12B body).
pub const CMD_PTZ_WITH_SPEED: u32 = 0x0003_0203;
/// v99 (`0x63`) command id for `NET_DVR_GET_PTZPOS` (4B channel body).
pub const CMD_GET_PTZPOS: u32 = 0x0003_0292;
/// v99 (`0x63`) command id for `NET_DVR_GET_DECODERCFG_V30` (4B channel body).
pub const CMD_GET_DECODERCFG_V30: u32 = 0x0011_0070;
/// v99 (`0x63`) command id for `NET_DVR_STDXMLConfig` (ISAPI-over-TCP/8000).
pub const CMD_STD_XML_CONFIG: u32 = 0x0011_7000;

/// Minimum PTZ movement speed supported by Hikvision devices.
pub const PTZ_SPEED_MIN: u8 = 1;
/// Maximum PTZ movement speed supported by Hikvision devices.
pub const PTZ_SPEED_MAX: u8 = 7;

/// Standard Hikvision PTZ movement and lens control commands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum PtzCommand {
    ZoomIn = 11,
    ZoomOut = 12,
    FocusNear = 13,
    FocusFar = 14,
    IrisOpen = 15,
    IrisClose = 16,
    TiltUp = 21,
    TiltDown = 22,
    PanLeft = 23,
    PanRight = 24,
    UpLeft = 25,
    UpRight = 26,
    DownLeft = 27,
    DownRight = 28,
    PanAuto = 29,
}

impl PtzCommand {
    /// Numeric Hikvision SDK command code.
    pub const fn as_u32(self) -> u32 {
        self as u32
    }

    /// Convert a numeric Hikvision command code back to [`PtzCommand`].
    pub const fn from_u32(code: u32) -> Option<Self> {
        match code {
            11 => Some(Self::ZoomIn),
            12 => Some(Self::ZoomOut),
            13 => Some(Self::FocusNear),
            14 => Some(Self::FocusFar),
            15 => Some(Self::IrisOpen),
            16 => Some(Self::IrisClose),
            21 => Some(Self::TiltUp),
            22 => Some(Self::TiltDown),
            23 => Some(Self::PanLeft),
            24 => Some(Self::PanRight),
            25 => Some(Self::UpLeft),
            26 => Some(Self::UpRight),
            27 => Some(Self::DownLeft),
            28 => Some(Self::DownRight),
            29 => Some(Self::PanAuto),
            _ => None,
        }
    }

    /// Wire-encoded `i32` command value: positive `cmd` starts movement, `-(cmd + 1)` stops it.
    pub const fn wire_value(self, stop: bool) -> i32 {
        let raw = self as i32;
        if stop {
            -(raw + 1)
        } else {
            raw
        }
    }

    /// Human-readable English label for logs and UI status.
    pub const fn label(self) -> &'static str {
        match self {
            Self::ZoomIn => "Zoom In",
            Self::ZoomOut => "Zoom Out",
            Self::FocusNear => "Focus Near",
            Self::FocusFar => "Focus Far",
            Self::IrisOpen => "Iris Open",
            Self::IrisClose => "Iris Close",
            Self::TiltUp => "Tilt Up",
            Self::TiltDown => "Tilt Down",
            Self::PanLeft => "Pan Left",
            Self::PanRight => "Pan Right",
            Self::UpLeft => "Up-Left",
            Self::UpRight => "Up-Right",
            Self::DownLeft => "Down-Left",
            Self::DownRight => "Down-Right",
            Self::PanAuto => "Auto Pan",
        }
    }
}

/// Hikvision PTZ preset operations (`CMD_PTZ` with 12-byte body).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum PtzPresetAction {
    /// Save the current camera position to `preset_index` (`SET_PRESET = 8`).
    Set = 8,
    /// Clear `preset_index` (`CLE_PRESET = 9`).
    Clear = 9,
    /// Move the camera to `preset_index` (`GOTO_PRESET = 39`).
    Goto = 39,
}

impl PtzPresetAction {
    pub const fn as_u32(self) -> u32 {
        self as u32
    }

    pub const fn from_u32(code: u32) -> Option<Self> {
        match code {
            8 => Some(Self::Set),
            9 => Some(Self::Clear),
            39 => Some(Self::Goto),
            _ => None,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Set => "Set Preset",
            Self::Clear => "Clear Preset",
            Self::Goto => "Go to Preset",
        }
    }
}

/// PTZ capability summary reported by a device channel.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PtzCapability {
    /// `true` if the channel supports at least one PTZ / motorized lens capability.
    pub supported: bool,
    /// Pan / tilt directional movement support.
    pub pan_tilt: bool,
    /// Optical / motorized zoom support.
    pub zoom: bool,
    /// Motorized focus support.
    pub focus: bool,
    /// Motorized iris support.
    pub iris: bool,
    /// Preset save/recall support.
    pub presets: bool,
    /// Maximum preset slot number reported by the channel (0 if unknown or unsupported).
    pub max_presets: u32,
    /// 3D positioning / zoom box support (`<Support3DPTZ>true</Support3DPTZ>`).
    pub support_3d_ptz: bool,
    /// Speed control (`1..=7`) support.
    pub speed_supported: bool,
    /// Raw capability XML returned by the device (when available).
    pub raw_xml: Option<String>,
}

/// Build the 8-byte body for `CMD_PTZ` (`0x0003_0200`) movement start/stop.
pub fn build_ptz_body(channel: u32, cmd: PtzCommand, stop: bool) -> [u8; 8] {
    let mut body = [0u8; 8];
    body[0..4].copy_from_slice(&channel.to_be_bytes());
    body[4..8].copy_from_slice(&cmd.wire_value(stop).to_be_bytes());
    body
}

/// Build the 12-byte body for `CMD_PTZ_WITH_SPEED` (`0x0003_0203`), clamping speed to `1..=7`.
pub fn build_ptz_speed_body(channel: u32, cmd: PtzCommand, stop: bool, speed: u8) -> [u8; 12] {
    let spd = u32::from(speed.clamp(PTZ_SPEED_MIN, PTZ_SPEED_MAX));
    let mut body = [0u8; 12];
    body[0..4].copy_from_slice(&channel.to_be_bytes());
    body[4..8].copy_from_slice(&cmd.wire_value(stop).to_be_bytes());
    body[8..12].copy_from_slice(&spd.to_be_bytes());
    body
}

/// Build the 12-byte body for `CMD_PTZ` (`0x0003_0200`) preset set/clear/goto.
pub fn build_ptz_preset_body(
    channel: u32,
    action: PtzPresetAction,
    preset_index: u32,
) -> [u8; 12] {
    let idx = preset_index.max(1);
    let mut body = [0u8; 12];
    body[0..4].copy_from_slice(&channel.to_be_bytes());
    body[4..8].copy_from_slice(&action.as_u32().to_be_bytes());
    body[8..12].copy_from_slice(&idx.to_be_bytes());
    body
}

/// Build the body for `CMD_GET_DEVICE_ABILITY` (`0x0001_1000`) requesting `<PTZAbility>` XML.
pub fn build_ptz_ability_body(channel: u32) -> Vec<u8> {
    let xml = format!("<PTZAbility version='2.0'><channelNO>{channel}</channelNO></PTZAbility>");
    let mut body = Vec::with_capacity(4 + xml.len());
    body.extend_from_slice(&DEVICE_ABILITY_INFO.to_be_bytes());
    body.extend_from_slice(xml.as_bytes());
    body
}

/// Build the body for `CMD_STD_XML_CONFIG` (`0x0011_7000`) performing a `GET` ISAPI query.
pub fn build_std_xml_get_body(path: &str) -> Vec<u8> {
    let req_line = format!("GET {path}\r\n");
    let url_len = req_line.len() as u32;
    let payload_len = url_len + 12;
    let mut body = Vec::with_capacity(20 + req_line.len());
    body.extend_from_slice(&0u32.to_be_bytes());
    body.extend_from_slice(&0u32.to_be_bytes());
    body.extend_from_slice(&payload_len.to_be_bytes());
    body.extend_from_slice(&url_len.to_be_bytes());
    body.extend_from_slice(&[0x01, 0x00, 0x00, 0x00]);
    body.extend_from_slice(req_line.as_bytes());
    body
}

/// Parse a Hikvision `<PTZAbility>` or `<PTZChannelCap>` XML payload into [`PtzCapability`].
pub fn parse_ptz_ability_xml(xml: &str) -> PtzCapability {
    let trimmed = xml.trim_matches(|c: char| c == '\0' || c.is_whitespace());
    let mut cap = PtzCapability {
        raw_xml: if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_string())
        },
        ..Default::default()
    };
    if trimmed.is_empty() {
        return cap;
    }

    let lower = trimmed.to_ascii_lowercase();

    // Reject error / not-supported ResponseStatus XMLs cleanly.
    if lower.contains("<responsestatus") && lower.contains("notsupport") {
        return cap;
    }

    // 1. Preset count: `<presetNum min="1" max="300"/>` or `<maxPresetNum>300</maxPresetNum>`
    if let Some(max_p) = extract_tag_attr_u32(&lower, "presetnum", "max")
        .or_else(|| extract_tag_u32(&lower, "maxpresetnum"))
    {
        cap.max_presets = max_p;
        if max_p > 0 {
            cap.presets = true;
        }
    }

    // 2. 3D PTZ flag: `<Support3DPTZ>true</Support3DPTZ>`
    if let Some(val) = extract_tag_text(&lower, "support3dptz") {
        cap.support_3d_ptz = val == "true" || val == "1";
    }

    // 3. Patrol / pattern capability counts (`max="N"` with N > 0)
    let has_patrol = extract_tag_attr_u32(&lower, "patrolnum", "max").is_some_and(|n| n > 0)
        || extract_tag_u32(&lower, "maxpatrolnum").is_some_and(|n| n > 0);
    let has_pattern = extract_tag_attr_u32(&lower, "patternnum", "max").is_some_and(|n| n > 0)
        || extract_tag_u32(&lower, "maxpatternnum").is_some_and(|n| n > 0);

    // 4. Pan/Tilt/Zoom/Focus/Iris & speed indicators across PTZAbility and ISAPI PTZChannelCap
    let has_pan_tilt_tags = contains_any_tag(
        &lower,
        &[
            "<pantilt",
            "<panpos",
            "<tiltpos",
            "<ptzpos",
            "<ptzbasic",
            "<ptzcontrol",
            "<absolutehigh",
            "<continuous",
            "<parkaction",
            "<ptzchannelcap",
            "<pantiltspeed",
        ],
    );
    let has_zoom_tags = contains_any_tag(
        &lower,
        &[
            "<zoom",
            "<opticalzoom",
            "<zoompos",
            "<zoomspeed",
            "<zoomratio",
            "<maxopticalzoom",
        ],
    );
    let has_focus_tags = contains_any_tag(&lower, &["<focus", "<focusstyle", "<focusmode"]);
    let has_iris_tags = contains_any_tag(&lower, &["<iris", "<irismode"]);
    let has_speed_tags = contains_any_tag(
        &lower,
        &[
            "<controlspeed",
            "<basicspeed",
            "<pantiltspeed",
            "<ptzspeed",
            "<speed",
        ],
    );

    cap.pan_tilt =
        has_pan_tilt_tags || cap.presets || cap.support_3d_ptz || has_patrol || has_pattern;
    cap.zoom = has_zoom_tags || cap.support_3d_ptz || cap.presets;
    cap.focus = has_focus_tags || cap.zoom;
    cap.iris = has_iris_tags || cap.presets;
    cap.speed_supported = has_speed_tags || cap.pan_tilt || cap.zoom;
    cap.supported = cap.pan_tilt || cap.zoom || cap.focus || cap.iris || cap.presets;

    cap
}

fn contains_any_tag(lower_xml: &str, needles: &[&str]) -> bool {
    needles.iter().any(|n| lower_xml.contains(n))
}

fn extract_tag_text<'a>(lower_xml: &'a str, tag: &str) -> Option<&'a str> {
    let open = format!("<{tag}");
    let start = lower_xml.find(&open)?;
    let after_open = &lower_xml[start + open.len()..];
    let gt = after_open.find('>')?;
    let inner = &after_open[gt + 1..];
    let close = format!("</{tag}>");
    let end = inner.find(&close)?;
    Some(inner[..end].trim())
}

fn extract_tag_u32(lower_xml: &str, tag: &str) -> Option<u32> {
    extract_tag_text(lower_xml, tag)?.parse().ok()
}

fn extract_tag_attr_u32(lower_xml: &str, tag: &str, attr: &str) -> Option<u32> {
    let open = format!("<{tag}");
    let start = lower_xml.find(&open)?;
    let rest = &lower_xml[start + open.len()..];
    let gt = rest.find('>')?;
    let header = &rest[..gt];

    for quote in ['"', '\''] {
        let pat = format!("{attr}={quote}");
        if let Some(pos) = header.find(&pat) {
            let val_rest = &header[pos + pat.len()..];
            if let Some(end) = val_rest.find(quote) {
                if let Ok(v) = val_rest[..end].trim().parse::<u32>() {
                    return Some(v);
                }
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wire_bodies_match_captured_sdk_packets() {
        // NET_DVR_PTZControl_Other(ch=33, TILT_UP=21, stop=0/1)
        assert_eq!(
            build_ptz_body(33, PtzCommand::TiltUp, false),
            [0x00, 0x00, 0x00, 0x21, 0x00, 0x00, 0x00, 0x15]
        );
        assert_eq!(
            build_ptz_body(33, PtzCommand::TiltUp, true),
            [0x00, 0x00, 0x00, 0x21, 0xff, 0xff, 0xff, 0xea]
        );

        // NET_DVR_PTZControlWithSpeed_Other(ch=33, ZOOM_IN=11, stop=0/1, speed=5)
        assert_eq!(
            build_ptz_speed_body(33, PtzCommand::ZoomIn, false, 5),
            [0x00, 0x00, 0x00, 0x21, 0x00, 0x00, 0x00, 0x0b, 0x00, 0x00, 0x00, 0x05]
        );
        assert_eq!(
            build_ptz_speed_body(33, PtzCommand::ZoomIn, true, 5),
            [0x00, 0x00, 0x00, 0x21, 0xff, 0xff, 0xff, 0xf4, 0x00, 0x00, 0x00, 0x05]
        );
        // Speed clamped to 1..=7
        assert_eq!(
            build_ptz_speed_body(33, PtzCommand::UpLeft, false, 0)[8..12],
            1u32.to_be_bytes()
        );
        assert_eq!(
            build_ptz_speed_body(33, PtzCommand::UpLeft, false, 99)[8..12],
            7u32.to_be_bytes()
        );

        // NET_DVR_PTZPreset_Other(ch=33, GOTO_PRESET=39, preset=1)
        assert_eq!(
            build_ptz_preset_body(33, PtzPresetAction::Goto, 1),
            [0x00, 0x00, 0x00, 0x21, 0x00, 0x00, 0x00, 0x27, 0x00, 0x00, 0x00, 0x01]
        );
        assert_eq!(
            build_ptz_preset_body(33, PtzPresetAction::Set, 2),
            [0x00, 0x00, 0x00, 0x21, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00, 0x02]
        );
        assert_eq!(
            build_ptz_preset_body(33, PtzPresetAction::Clear, 2),
            [0x00, 0x00, 0x00, 0x21, 0x00, 0x00, 0x00, 0x09, 0x00, 0x00, 0x00, 0x02]
        );
    }

    #[test]
    fn parse_ptz_ability_xml_distinguishes_fixed_dome_and_varifocal() {
        // Real fixed-camera XML returned by DS-7832N channels 33..64
        let fixed_xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<PTZAbility version ="2.0">
<channelNO>33</channelNO>
<Preset>
<presetNum min="0" max="0"/>
</Preset>
<Support3DPTZ>false</Support3DPTZ>
</PTZAbility>"#;
        let cap_fixed = parse_ptz_ability_xml(fixed_xml);
        assert!(!cap_fixed.supported);
        assert!(!cap_fixed.pan_tilt);
        assert!(!cap_fixed.presets);
        assert_eq!(cap_fixed.max_presets, 0);

        // Typical Hikvision PTZ speed dome XML
        let dome_xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<PTZAbility version="2.0">
<channelNO>33</channelNO>
<Preset><presetNum min="1" max="300"/></Preset>
<Patrol><patrolNum min="1" max="8"/></Patrol>
<Support3DPTZ>true</Support3DPTZ>
<ControlSpeed min="1" max="7"/>
</PTZAbility>"#;
        let cap_dome = parse_ptz_ability_xml(dome_xml);
        assert!(cap_dome.supported);
        assert!(cap_dome.pan_tilt);
        assert!(cap_dome.zoom);
        assert!(cap_dome.presets);
        assert_eq!(cap_dome.max_presets, 300);
        assert!(cap_dome.support_3d_ptz);
        assert!(cap_dome.speed_supported);

        // Motorized varifocal (zoom/focus only, no presets/pan-tilt)
        let varifocal_xml = r#"<PTZAbility version="2.0">
<channelNO>34</channelNO>
<Preset><presetNum min="0" max="0"/></Preset>
<Zoom><opticalZoom min="1" max="4"/></Zoom>
<Focus><focusStyle>auto</focusStyle></Focus>
<Support3DPTZ>false</Support3DPTZ>
</PTZAbility>"#;
        let cap_vf = parse_ptz_ability_xml(varifocal_xml);
        assert!(cap_vf.supported);
        assert!(!cap_vf.pan_tilt);
        assert!(cap_vf.zoom);
        assert!(cap_vf.focus);

        // ISAPI ResponseStatus notSupport rejected cleanly
        let err_xml = r#"<ResponseStatus version="1.0"><statusCode>4</statusCode><subStatusCode>notSupport</subStatusCode></ResponseStatus>"#;
        assert!(!parse_ptz_ability_xml(err_xml).supported);
    }

    #[test]
    fn build_std_xml_get_body_matches_captured_layout() {
        let body = build_std_xml_get_body("/ISAPI/PTZCtrl/channels/1/capabilities");
        assert_eq!(body.len(), 64);
        assert_eq!(&body[8..12], &56u32.to_be_bytes());
        assert_eq!(&body[12..16], &44u32.to_be_bytes());
        assert_eq!(&body[16..20], &[0x01, 0x00, 0x00, 0x00]);
        assert_eq!(&body[20..], b"GET /ISAPI/PTZCtrl/channels/1/capabilities\r\n");
    }
}
