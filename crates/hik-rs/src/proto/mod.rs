//! Hikvision private protocol (TCP/8000), implemented from wire observation of
//! the vendor SDK.  No vendor binary is linked or required at runtime.

pub mod channels;
pub mod checksum;
pub mod frame;
pub mod login;
pub mod stream;
pub mod usercode;

pub use channels::{
    build_channel_list, fallback_channels_from_login, filter_usable_channels,
    parse_digital_channel_state, parse_ipparacfg_v40, ChannelInfo, DigitalSlotInfo,
    IpDeviceInfo, IpParaCfgV40Group, CMD_GET_DIGITAL_CHANNEL_STATE, CMD_GET_IPPARACFG_V40,
};
pub use checksum::{
    aes128_encrypt_rounds, build_v99_header, build_v99_header_at, expected_user_id_from_s1,
    v99_command_checksum, V99SessionAuth, DEFAULT_CLIENT_IP, DEFAULT_CLIENT_MAC,
    V99_PROTO_VERSION,
};

pub use frame::{
    build_request, parse_frame, Frame, FrameReader, Family, CMD_LOGIN, CLIENT_SESSION, MAGIC,
    REQUEST_HDR_LEN, REPLY_HDR_LEN, VARIANT_LOGIN, VARIANT_STREAM,
};
pub use login::{
    build_c1, build_c2, build_c2_with_password, describe_status, format_login_error,
    known_user_code, parse_login_failure, parse_s1, parse_s2, Challenge, LoginFailureInfo,
    LoginOptions, LoginResult, ProofContext, ProofScheme,
};
pub use usercode::{user_code, wrap_with_salts};
pub use stream::{MediaInfo, OwnedRtp, StreamEvent, StreamParser};
