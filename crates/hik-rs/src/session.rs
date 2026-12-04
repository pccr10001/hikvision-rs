//! Shared NVR login session and independent per-channel TCP media streams.
//!
//! A Hikvision NVR authenticates once via C1/S1/C2/S2 and issues an
//! `(edge_session, session_token)` pair that can be reused across up to 16+
//! concurrent independent TCP/8000 media connections (one dedicated `TcpStream`
//! per channel stream).
//!
//! [`NvrSession`] is cheaply `Clone + Send + Sync` and coordinates single-flight
//! re-login with a cooldown window so concurrent failing preview workers never
//! stampede the NVR or trigger its failed-attempt IP lockout.

use std::collections::VecDeque;
use std::io::{self, Read, Write};
use std::net::{Shutdown, TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock, Weak};
use std::thread;
use std::time::{Duration, Instant};

use crate::audio::{extract_audio_frames, is_audio_rtp_pt, AudioFrame, AudioInfo};
use crate::client::{
    build_preview_heartbeat, build_stream_request_v99, perform_login_on_stream, StreamType,
    MAX_SNIFF_PACKETS,
};
use crate::proto::channels::{
    build_channel_list, filter_usable_channels, parse_digital_channel_state, parse_ipparacfg_v40,
    ChannelInfo, CMD_GET_DIGITAL_CHANNEL_STATE, CMD_GET_IPPARACFG_V40,
};
use crate::proto::checksum::{build_v99_header, V99SessionAuth};
use crate::proto::login::{LoginOptions, LoginResult};
use crate::proto::stream::{is_video_rtp_pt, MediaInfo, OwnedRtp, StreamParser, StreamSlice};
use crate::rtp::{AccessUnit, AccessUnitAssembler, Codec};
use crate::Error;

/// Maximum per-`read()` OS socket timeout slice used internally by
/// [`OwnedMediaStream`] so [`StreamCancelHandle::cancel`] always unblocks
/// promptly on Windows Winsock even against a silent peer, while preserving
/// the full logical [`NvrConfig::read_timeout`].
const MAX_SOCKET_POLL_SLICE: Duration = Duration::from_millis(50);

/// Default periodic preview keepalive interval (`cmd = 0x0003_0006`) sent over
/// an active media TCP socket.
const PREVIEW_HEARTBEAT_INTERVAL: Duration = Duration::from_secs(10);

/// Status codes returned by Hikvision firmware indicating the session token or
/// v99 checksum is no longer valid and a fresh login is required.
fn is_session_expired_status(status: u32) -> bool {
    status == 0x1e || status == 0x97
}

/// Configuration for connecting and authenticating to an NVR.
#[derive(Debug, Clone)]
pub struct NvrConfig {
    pub addr: String,
    pub username: String,
    pub password: String,
    pub login_options: LoginOptions,
    pub connect_timeout: Duration,
    pub read_timeout: Duration,
    pub relogin_cooldown: Duration,
    /// Optional background health-check / auto-relogin interval for [`NvrSession`].
    /// When `Some(interval)`, a lightweight monitor thread periodically probes the
    /// NVR with [`NvrSession::check_alive`] and runs single-flight re-login if the
    /// session expired or the device went offline. Defaults to `None`.
    pub keepalive_interval: Option<Duration>,
    /// Interval for sending `0x0003_0006` preview keepalive heartbeats on active
    /// media TCP streams. Defaults to 10 seconds.
    pub stream_heartbeat_interval: Duration,
}

impl NvrConfig {
    pub fn new(
        addr: impl Into<String>,
        username: impl Into<String>,
        password: impl Into<String>,
    ) -> Self {
        NvrConfig {
            addr: addr.into(),
            username: username.into(),
            password: password.into(),
            login_options: LoginOptions::default(),
            connect_timeout: Duration::from_secs(5),
            read_timeout: Duration::from_secs(5),
            relogin_cooldown: Duration::from_secs(3),
            keepalive_interval: None,
            stream_heartbeat_interval: PREVIEW_HEARTBEAT_INTERVAL,
        }
    }

    /// Enable background session health probing & automatic single-flight re-login.
    pub fn with_keepalive(mut self, interval: Duration) -> Self {
        self.keepalive_interval = Some(interval);
        self
    }
}

/// Current lifecycle state of an [`NvrSession`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SessionState {
    Connected,
    Reconnecting,
    Disconnected,
    /// Permanent authentication failure (e.g. wrong password or locked account).
    /// Automatic re-login is halted until [`NvrSession::reconnect`] or
    /// [`NvrSession::reconnect_with_credentials`] is called explicitly.
    AuthFailed(String),
}

/// Lifecycle events emitted by [`NvrSession`] to an optional observer callback.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SessionEvent {
    Connected { addr: String, generation: u64 },
    Disconnected { addr: String, reason: String },
    Reconnecting { addr: String, reason: String },
    Reconnected { addr: String, generation: u64 },
    AuthFailed { addr: String, reason: String },
}

/// Observer callback type for [`NvrSession`] lifecycle events.
pub type SessionEventCallback = Arc<dyn Fn(SessionEvent) + Send + Sync>;

/// Immutable snapshot of an authenticated NVR session at a given `generation`.
#[derive(Debug, Clone)]
pub struct SessionSnapshot {
    pub addr: String,
    pub edge_session: u32,
    pub session_token: [u8; 4],
    pub v99_auth: V99SessionAuth,
    pub login: LoginResult,
    pub generation: u64,
}

/// Thread-safe handle that immediately unblocks a reader in [`OwnedMediaStream`].
#[derive(Clone)]
pub struct StreamCancelHandle {
    cancelled: Arc<AtomicBool>,
    socket: Arc<Mutex<Option<TcpStream>>>,
}

impl StreamCancelHandle {
    /// Mark the stream cancelled and shut down the underlying TCP socket so any
    /// blocked `read()` returns immediately.
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
        if let Ok(mut guard) = self.socket.lock() {
            if let Some(sock) = guard.take() {
                let _ = sock.shutdown(Shutdown::Both);
            }
        }
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst)
    }
}

impl std::fmt::Debug for StreamCancelHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StreamCancelHandle")
            .field("cancelled", &self.is_cancelled())
            .finish()
    }
}

struct KeepaliveControl {
    stop: AtomicBool,
    mu: Mutex<()>,
    cv: Condvar,
}

impl KeepaliveControl {
    fn new() -> Self {
        KeepaliveControl {
            stop: AtomicBool::new(false),
            mu: Mutex::new(()),
            cv: Condvar::new(),
        }
    }

    fn signal_stop(&self) {
        self.stop.store(true, Ordering::SeqCst);
        let _g = self.mu.lock().expect("keepalive control poisoned");
        self.cv.notify_all();
    }

    fn wait_interval(&self, interval: Duration) -> bool {
        let mut guard = self.mu.lock().expect("keepalive control poisoned");
        let deadline = Instant::now() + interval;
        loop {
            if self.stop.load(Ordering::SeqCst) {
                return true;
            }
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            let (g, _) = self
                .cv
                .wait_timeout(guard, deadline - now)
                .expect("keepalive condvar poisoned");
            guard = g;
        }
    }
}

struct NvrSessionInner {
    config: NvrConfig,
    credentials: RwLock<(String, String)>,
    snapshot: RwLock<SessionSnapshot>,
    state: RwLock<SessionState>,
    disconnected: AtomicBool,
    control_socket: Mutex<Option<TcpStream>>,
    relogin_lock: Mutex<Option<Instant>>,
    active_streams: Mutex<Vec<StreamCancelHandle>>,
    event_cb: RwLock<Option<SessionEventCallback>>,
    keepalive_ctrl: Mutex<Option<Arc<KeepaliveControl>>>,
}

impl NvrSessionInner {
    fn emit_event(&self, event: SessionEvent) {
        let cb = self
            .event_cb
            .read()
            .expect("session event_cb lock poisoned")
            .clone();
        if let Some(cb) = cb {
            cb(event);
        }
    }

    fn set_state(&self, new_state: SessionState) {
        let mut st = self.state.write().expect("session state lock poisoned");
        *st = new_state;
    }

    fn check_usable(&self) -> Result<(), Error> {
        if self.disconnected.load(Ordering::SeqCst) {
            return Err(Error::Disconnected("session disconnected".into()));
        }
        let st = self.state.read().expect("session state lock poisoned");
        if let SessionState::AuthFailed(ref msg) = *st {
            return Err(Error::Auth(msg.clone()));
        }
        Ok(())
    }

    fn cancel_all_active_streams(&self) {
        if let Ok(mut guard) = self.active_streams.lock() {
            for h in guard.drain(..) {
                h.cancel();
            }
        }
    }

    fn stop_keepalive(&self) {
        if let Ok(mut guard) = self.keepalive_ctrl.lock() {
            if let Some(ctrl) = guard.take() {
                ctrl.signal_stop();
            }
        }
    }
}

impl Drop for NvrSessionInner {
    fn drop(&mut self) {
        self.disconnected.store(true, Ordering::SeqCst);
        self.stop_keepalive();
        self.cancel_all_active_streams();
        if let Ok(mut guard) = self.control_socket.lock() {
            if let Some(sock) = guard.take() {
                let _ = sock.shutdown(Shutdown::Both);
            }
        }
    }
}

/// Shared, thread-safe NVR session (`Clone + Send + Sync`).
///
/// Logs in once and opens independent TCP connections per channel preview stream.
#[derive(Clone)]
pub struct NvrSession {
    inner: Arc<NvrSessionInner>,
}

impl std::fmt::Debug for NvrSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let snap = self.snapshot();
        f.debug_struct("NvrSession")
            .field("addr", &snap.addr)
            .field("serial", &snap.login.serial)
            .field("generation", &snap.generation)
            .field("state", &self.state())
            .finish()
    }
}

impl NvrSession {
    /// Authenticate once (C1/S1/C2/S2) and create a shared session handle.
    pub fn connect(config: NvrConfig) -> Result<Self, Error> {
        let (control, v99_auth, login) =
            do_nvr_login(&config, &config.username, &config.password)?;
        let snapshot = SessionSnapshot {
            addr: config.addr.clone(),
            edge_session: v99_auth.s1_session,
            session_token: login.session_token,
            v99_auth,
            login,
            generation: 1,
        };
        let keepalive_interval = config.keepalive_interval;
        let creds = (config.username.clone(), config.password.clone());
        let session = NvrSession {
            inner: Arc::new(NvrSessionInner {
                config,
                credentials: RwLock::new(creds),
                snapshot: RwLock::new(snapshot),
                state: RwLock::new(SessionState::Connected),
                disconnected: AtomicBool::new(false),
                control_socket: Mutex::new(Some(control)),
                relogin_lock: Mutex::new(None),
                active_streams: Mutex::new(Vec::new()),
                event_cb: RwLock::new(None),
                keepalive_ctrl: Mutex::new(None),
            }),
        };
        if let Some(interval) = keepalive_interval {
            session.start_keepalive_monitor(interval);
        }
        Ok(session)
    }

    pub fn config(&self) -> &NvrConfig {
        &self.inner.config
    }

    pub fn snapshot(&self) -> SessionSnapshot {
        self.inner
            .snapshot
            .read()
            .expect("session snapshot lock poisoned")
            .clone()
    }

    /// Return the current lifecycle state of this session.
    pub fn state(&self) -> SessionState {
        self.inner
            .state
            .read()
            .expect("session state lock poisoned")
            .clone()
    }

    /// Returns `true` when the session is currently in [`SessionState::Connected`].
    pub fn is_connected(&self) -> bool {
        !self.inner.disconnected.load(Ordering::SeqCst)
            && matches!(self.state(), SessionState::Connected)
    }

    /// Returns `true` after [`NvrSession::disconnect`] has been called (until
    /// [`NvrSession::reconnect`] succeeds).
    pub fn is_disconnected(&self) -> bool {
        self.inner.disconnected.load(Ordering::SeqCst)
    }

    /// Number of active (non-cancelled) [`OwnedMediaStream`] handles opened from
    /// this session.
    pub fn active_stream_count(&self) -> usize {
        let mut guard = self
            .inner
            .active_streams
            .lock()
            .expect("active_streams lock poisoned");
        guard.retain(|h| !h.is_cancelled());
        guard.len()
    }

    /// Register an observer callback notified of session disconnect/reconnect
    /// and authentication failure events.
    pub fn set_event_callback(&self, cb: SessionEventCallback) {
        let mut guard = self
            .inner
            .event_cb
            .write()
            .expect("session event_cb lock poisoned");
        *guard = Some(cb);
    }

    /// Remove any previously registered session event callback.
    pub fn clear_event_callback(&self) {
        let mut guard = self
            .inner
            .event_cb
            .write()
            .expect("session event_cb lock poisoned");
        *guard = None;
    }

    /// Explicitly disconnect this session.
    ///
    /// Closes the control socket, stops any background keepalive monitor,
    /// immediately cancels every active [`OwnedMediaStream`] opened from this
    /// session, and transitions the session into [`SessionState::Disconnected`].
    /// Subsequent operations fail fast with [`Error::Disconnected`] until
    /// [`NvrSession::reconnect`] is called.
    pub fn disconnect(&self) {
        let was_disconnected = self.inner.disconnected.swap(true, Ordering::SeqCst);
        self.inner.stop_keepalive();
        self.inner.cancel_all_active_streams();
        if let Ok(mut guard) = self.inner.control_socket.lock() {
            if let Some(sock) = guard.take() {
                let _ = sock.shutdown(Shutdown::Both);
            }
        }
        self.inner.set_state(SessionState::Disconnected);
        if !was_disconnected {
            self.inner.emit_event(SessionEvent::Disconnected {
                addr: self.inner.config.addr.clone(),
                reason: "disconnected by client".into(),
            });
        }
    }

    /// Force an explicit re-login, clearing any prior [`SessionState::Disconnected`]
    /// or [`SessionState::AuthFailed`] state and bypassing the automatic relogin
    /// cooldown.
    pub fn reconnect(&self) -> Result<SessionSnapshot, Error> {
        let mut last_attempt = self
            .inner
            .relogin_lock
            .lock()
            .expect("relogin lock poisoned");

        let current_gen = self.snapshot().generation;
        self.inner.disconnected.store(false, Ordering::SeqCst);
        self.inner.set_state(SessionState::Reconnecting);
        self.inner.emit_event(SessionEvent::Reconnecting {
            addr: self.inner.config.addr.clone(),
            reason: "explicit reconnect".into(),
        });

        let (user, pass) = self
            .inner
            .credentials
            .read()
            .expect("credentials lock poisoned")
            .clone();
        *last_attempt = Some(Instant::now());

        let (new_control, v99_auth, login) = match do_nvr_login(&self.inner.config, &user, &pass) {
            Ok(ok) => ok,
            Err(Error::Auth(msg)) => {
                self.inner.set_state(SessionState::AuthFailed(msg.clone()));
                self.inner.emit_event(SessionEvent::AuthFailed {
                    addr: self.inner.config.addr.clone(),
                    reason: msg.clone(),
                });
                return Err(Error::Auth(msg));
            }
            Err(err) => {
                self.inner.set_state(SessionState::Disconnected);
                self.inner.emit_event(SessionEvent::Disconnected {
                    addr: self.inner.config.addr.clone(),
                    reason: err.to_string(),
                });
                return Err(err);
            }
        };

        let new_snap = SessionSnapshot {
            addr: self.inner.config.addr.clone(),
            edge_session: v99_auth.s1_session,
            session_token: login.session_token,
            v99_auth,
            login,
            generation: current_gen + 1,
        };
        {
            let mut snap_guard = self
                .inner
                .snapshot
                .write()
                .expect("session snapshot lock poisoned");
            *snap_guard = new_snap.clone();
        }
        {
            let mut ctrl_guard = self
                .inner
                .control_socket
                .lock()
                .expect("control socket lock poisoned");
            if let Some(old) = ctrl_guard.replace(new_control) {
                let _ = old.shutdown(Shutdown::Both);
            }
        }
        self.inner.set_state(SessionState::Connected);
        drop(last_attempt);

        if let Some(interval) = self.inner.config.keepalive_interval {
            self.start_keepalive_monitor(interval);
        }
        self.inner.emit_event(SessionEvent::Reconnected {
            addr: self.inner.config.addr.clone(),
            generation: new_snap.generation,
        });
        Ok(new_snap)
    }

    /// Update stored login credentials and perform an explicit [`NvrSession::reconnect`].
    ///
    /// Useful for recovering after [`SessionState::AuthFailed`] when the NVR
    /// password has been changed.
    pub fn reconnect_with_credentials(
        &self,
        username: impl Into<String>,
        password: impl Into<String>,
    ) -> Result<SessionSnapshot, Error> {
        {
            let mut creds = self
                .inner
                .credentials
                .write()
                .expect("credentials lock poisoned");
            *creds = (username.into(), password.into());
        }
        self.reconnect()
    }

    /// Actively probe the device to verify TCP reachability and session validity.
    ///
    /// Returns `Ok(())` if the device is reachable and accepted the current
    /// session token/checksum, `Err(Error::SessionExpired)` if the device
    /// rejected the session (`0x1e`/`0x97`), `Err(Error::Disconnected)` if
    /// disconnected, or `Err(Error::Io)` if unreachable.
    pub fn check_alive(&self) -> Result<(), Error> {
        self.inner.check_usable()?;
        let snap = self.snapshot();
        match self.v99_request_once(&snap, CMD_GET_DIGITAL_CHANNEL_STATE, &[]) {
            Ok(_) => Ok(()),
            Err(Error::SessionExpired(m)) => Err(Error::SessionExpired(m)),
            Err(Error::Io(e)) => Err(Error::Io(e)),
            Err(Error::Disconnected(m)) => Err(Error::Disconnected(m)),
            Err(Error::Auth(m)) => Err(Error::Auth(m)),
            // Device-level command rejections such as status 7 (unsupported on a
            // single-channel IPC) still prove the device is reachable and validated
            // both user_id (0x1e) and v99 checksum (0x97).
            Err(Error::Protocol(_)) => Ok(()),
        }
    }

    /// Start (or restart) the optional background keepalive/health-monitor thread.
    pub fn start_keepalive_monitor(&self, interval: Duration) {
        let interval = interval.max(Duration::from_millis(50));
        self.inner.stop_keepalive();

        let ctrl = Arc::new(KeepaliveControl::new());
        {
            let mut guard = self
                .inner
                .keepalive_ctrl
                .lock()
                .expect("keepalive_ctrl lock poisoned");
            *guard = Some(Arc::clone(&ctrl));
        }

        let weak: Weak<NvrSessionInner> = Arc::downgrade(&self.inner);
        let _ = thread::Builder::new()
            .name("hik-nvr-keepalive".into())
            .spawn(move || {
                while !ctrl.wait_interval(interval) {
                    let Some(inner) = weak.upgrade() else {
                        break;
                    };
                    if inner.disconnected.load(Ordering::SeqCst) {
                        break;
                    }
                    if matches!(
                        *inner.state.read().expect("session state lock poisoned"),
                        SessionState::AuthFailed(_)
                    ) {
                        break;
                    }
                    let sess = NvrSession { inner };
                    let probe_gen = sess.snapshot().generation;
                    if let Err(err) = sess.check_alive() {
                        if err.is_disconnected() || err.is_auth() {
                            break;
                        }
                        match sess.relogin_if_stale(probe_gen) {
                            Ok(_) => {}
                            Err(e) if e.is_auth() || e.is_disconnected() => break,
                            Err(_) => {}
                        }
                    }
                }
            });
    }

    /// Single-flight mutex-coordinated re-login with cooldown and auth-failure
    /// circuit-breaker protection.
    ///
    /// * Returns [`Error::Disconnected`] immediately if [`NvrSession::disconnect`]
    ///   was called.
    /// * Returns the latched [`Error::Auth`] immediately if an earlier re-login
    ///   failed authentication (preventing concurrent workers from triggering
    ///   Hikvision's failed-login IP lockout).
    /// * If another worker has already refreshed the session past `failed_generation`,
    ///   returns the newer [`SessionSnapshot`] immediately without hitting the NVR.
    /// * Otherwise enforces [`NvrConfig::relogin_cooldown`] so 16 failing streams
    ///   never stampede the NVR.
    pub fn relogin_if_stale(&self, failed_generation: u64) -> Result<SessionSnapshot, Error> {
        self.inner.check_usable()?;

        // Fast path: already refreshed by another worker.
        {
            let cur = self
                .inner
                .snapshot
                .read()
                .expect("session snapshot lock poisoned");
            if cur.generation > failed_generation {
                return Ok(cur.clone());
            }
        }

        // Single-flight mutex path.
        let mut last_attempt = self
            .inner
            .relogin_lock
            .lock()
            .expect("relogin lock poisoned");

        // Re-check disconnect/auth latch and generation under the mutex.
        self.inner.check_usable()?;
        let current_gen = {
            let cur = self
                .inner
                .snapshot
                .read()
                .expect("session snapshot lock poisoned");
            if cur.generation > failed_generation {
                return Ok(cur.clone());
            }
            cur.generation
        };

        if let Some(prev_at) = *last_attempt {
            let elapsed = prev_at.elapsed();
            if elapsed < self.inner.config.relogin_cooldown {
                let remaining = self.inner.config.relogin_cooldown - elapsed;
                return Err(Error::Protocol(format!(
                    "relogin cooldown active ({} ms remaining)",
                    remaining.as_millis()
                )));
            }
        }

        self.inner.set_state(SessionState::Reconnecting);
        self.inner.emit_event(SessionEvent::Reconnecting {
            addr: self.inner.config.addr.clone(),
            reason: format!("refreshing stale session generation {failed_generation}"),
        });

        let (user, pass) = self
            .inner
            .credentials
            .read()
            .expect("credentials lock poisoned")
            .clone();
        *last_attempt = Some(Instant::now());

        let (new_control, v99_auth, login) = match do_nvr_login(&self.inner.config, &user, &pass) {
            Ok(ok) => ok,
            Err(Error::Auth(msg)) => {
                // Circuit breaker: latch permanent auth failure so no other
                // worker keeps hammering the NVR and locking the IP.
                self.inner.set_state(SessionState::AuthFailed(msg.clone()));
                self.inner.emit_event(SessionEvent::AuthFailed {
                    addr: self.inner.config.addr.clone(),
                    reason: msg.clone(),
                });
                return Err(Error::Auth(msg));
            }
            Err(err) => {
                self.inner.emit_event(SessionEvent::Disconnected {
                    addr: self.inner.config.addr.clone(),
                    reason: err.to_string(),
                });
                return Err(err);
            }
        };

        // Guard against explicit disconnect() racing while login was in flight.
        if self.inner.disconnected.load(Ordering::SeqCst) {
            let _ = new_control.shutdown(Shutdown::Both);
            return Err(Error::Disconnected("session disconnected during relogin".into()));
        }

        let new_snap = SessionSnapshot {
            addr: self.inner.config.addr.clone(),
            edge_session: v99_auth.s1_session,
            session_token: login.session_token,
            v99_auth,
            login,
            generation: current_gen + 1,
        };

        {
            let mut snap_guard = self
                .inner
                .snapshot
                .write()
                .expect("session snapshot lock poisoned");
            *snap_guard = new_snap.clone();
        }
        {
            let mut ctrl_guard = self
                .inner
                .control_socket
                .lock()
                .expect("control socket lock poisoned");
            if let Some(old) = ctrl_guard.replace(new_control) {
                let _ = old.shutdown(Shutdown::Both);
            }
        }
        self.inner.set_state(SessionState::Connected);
        drop(last_attempt);

        self.inner.emit_event(SessionEvent::Reconnected {
            addr: self.inner.config.addr.clone(),
            generation: new_snap.generation,
        });
        Ok(new_snap)
    }

    /// Execute a short-lived v99 (`0x63`) command transaction over a fresh TCP/8000
    /// connection and return the reply payload (bytes after the 16-byte header).
    ///
    /// Automatically performs a single-flight [`NvrSession::relogin_if_stale`]
    /// and retries once if the device reports an expired session (`0x1e` / `0x97`)
    /// or a transient I/O error.
    pub fn v99_request(&self, cmd: u32, body: &[u8]) -> Result<Vec<u8>, Error> {
        self.inner.check_usable()?;
        let snap = self.snapshot();
        match self.v99_request_once(&snap, cmd, body) {
            Ok(payload) => Ok(payload),
            Err(first_err) if first_err.is_session_expired() || matches!(first_err, Error::Io(_)) => {
                match self.relogin_if_stale(snap.generation) {
                    Ok(fresh_snap) => self.v99_request_once(&fresh_snap, cmd, body),
                    Err(e) if e.is_auth() || e.is_disconnected() => Err(e),
                    Err(_) => Err(first_err),
                }
            }
            Err(e) => Err(e),
        }
    }

    fn v99_request_once(
        &self,
        snap: &SessionSnapshot,
        cmd: u32,
        body: &[u8],
    ) -> Result<Vec<u8>, Error> {
        let mut stream = connect_tcp(
            &snap.addr,
            self.inner.config.connect_timeout,
            self.inner.config.read_timeout,
        )?;
        let hdr = build_v99_header(cmd, body.len(), &snap.v99_auth);
        let mut req = Vec::with_capacity(32 + body.len());
        req.extend_from_slice(&hdr);
        req.extend_from_slice(body);
        stream.write_all(&req)?;

        let mut len_buf = [0u8; 4];
        stream.read_exact(&mut len_buf)?;
        let total = u32::from_be_bytes(len_buf) as usize;
        if !(16..=4 * 1024 * 1024).contains(&total) {
            return Err(Error::Protocol(format!(
                "unexpected v99 reply length {total} for cmd 0x{cmd:08x}"
            )));
        }
        let mut raw = vec![0u8; total];
        raw[0..4].copy_from_slice(&len_buf);
        stream.read_exact(&mut raw[4..])?;

        let status = u32::from_be_bytes([raw[8], raw[9], raw[10], raw[11]]);
        if status != 1 {
            let msg = format!(
                "v99 cmd 0x{cmd:08x} rejected with status {status} (0x{status:08x}: {})",
                crate::proto::login::describe_status(status)
            );
            if is_session_expired_status(status) {
                return Err(Error::SessionExpired(msg));
            }
            return Err(Error::Protocol(msg));
        }
        let reply_flags = u32::from_be_bytes([raw[12], raw[13], raw[14], raw[15]]);
        let mut payload = raw[16..].to_vec();
        // v99 replies carrying sensitive structs (e.g. IPPARACFG_V40 with camera
        // credentials) are encrypted in 16-byte AES-128-ECB blocks with R[0..16]
        // (ENCRYPT_LevelFiveDecrypt, 10 rounds).
        let needs_decrypt = (reply_flags & 0x0100_0000) != 0
            || (cmd == CMD_GET_IPPARACFG_V40
                && payload.len() >= crate::proto::channels::IPPARACFG_V40_LEN
                && payload[0..4] != (crate::proto::channels::IPPARACFG_V40_LEN as u32).to_be_bytes());
        if needs_decrypt && payload.len() >= 16 {
            use aes::cipher::{BlockDecrypt, KeyInit};
            let cipher = aes::Aes128::new((&snap.v99_auth.aes_key).into());
            let aligned = (payload.len() / 16) * 16;
            for blk in payload[..aligned].chunks_exact_mut(16) {
                cipher.decrypt_block(blk.into());
            }
        }
        Ok(payload)
    }

    /// Discover all channels (analog + digital/IP) directly from the device using
    /// `NET_DVR_GET_IPPARACFG_V40` (`0x0011_0154`) and
    /// `NET_DVR_GET_DIGITAL_CHANNEL_STATE` (`0x0011_611d`), falling back smoothly
    /// to S2 device info if either query is unsupported.
    pub fn discover_channels(&self) -> Vec<ChannelInfo> {
        let snap = self.snapshot();
        let mut groups = Vec::new();
        if let Ok(body0) = self.v99_request(CMD_GET_IPPARACFG_V40, &0u32.to_be_bytes()) {
            if let Some(g0) = parse_ipparacfg_v40(&body0) {
                let total_groups = g0.group_num.clamp(1, 4);
                groups.push(g0);
                for g_idx in 1..total_groups {
                    if let Ok(body_g) =
                        self.v99_request(CMD_GET_IPPARACFG_V40, &g_idx.to_be_bytes())
                    {
                        if let Some(g) = parse_ipparacfg_v40(&body_g) {
                            groups.push(g);
                        }
                    }
                }
            }
        }
        let digital_states = self
            .v99_request(CMD_GET_DIGITAL_CHANNEL_STATE, &[])
            .ok()
            .and_then(|b| parse_digital_channel_state(&b));

        build_channel_list(&snap.login, &groups, digital_states.as_deref())
    }

    /// Discover channels and return only the usable (online / enabled) channels.
    ///
    /// Falls back to all discovered channels if the device reports none online.
    pub fn usable_channels(&self) -> Vec<ChannelInfo> {
        filter_usable_channels(&self.discover_channels())
    }

    /// Query whether `channel` supports PTZ / motorized lens control.
    ///
    /// Probes `DEVICE_ABILITY_INFO` (`<PTZAbility>` XML, `0x0001_1000`) first, then
    /// falls back to `NET_DVR_GET_PTZPOS` (`0x0003_0292`), `NET_DVR_GET_DECODERCFG_V30`
    /// (`0x0011_0070`), and ISAPI `STDXMLConfig` (`0x0011_7000`) for older or
    /// ONVIF-bridged cameras.
    pub fn ptz_capability(&self, channel: u32) -> Result<crate::ptz::PtzCapability, Error> {
        use crate::ptz::{
            build_ptz_ability_body, build_std_xml_get_body, parse_ptz_ability_xml, PtzCapability,
            CMD_GET_DECODERCFG_V30, CMD_GET_DEVICE_ABILITY, CMD_GET_PTZPOS, CMD_STD_XML_CONFIG,
        };

        self.inner.check_usable()?;
        let mut cap = PtzCapability::default();

        // 1. Primary: <PTZAbility> XML via NET_DVR_GetDeviceAbility (0x0001_1000)
        match self.v99_request(CMD_GET_DEVICE_ABILITY, &build_ptz_ability_body(channel)) {
            Ok(payload) => {
                let xml = String::from_utf8_lossy(&payload);
                cap = parse_ptz_ability_xml(&xml);
                if cap.supported {
                    return Ok(cap);
                }
            }
            Err(e) if e.is_auth() || e.is_disconnected() => return Err(e),
            Err(_) => {}
        }

        // 2. Fallback: NET_DVR_GET_PTZPOS (0x0003_0292)
        match self.v99_request(CMD_GET_PTZPOS, &channel.to_be_bytes()) {
            Ok(payload) if !payload.is_empty() => {
                cap.supported = true;
                cap.pan_tilt = true;
                cap.zoom = true;
                cap.speed_supported = true;
                return Ok(cap);
            }
            Err(e) if e.is_auth() || e.is_disconnected() => return Err(e),
            _ => {}
        }

        // 3. Fallback: NET_DVR_GET_DECODERCFG_V30 (0x0011_0070) for RS-485 / legacy PTZ
        match self.v99_request(CMD_GET_DECODERCFG_V30, &channel.to_be_bytes()) {
            Ok(payload) if !payload.is_empty() => {
                cap.supported = true;
                cap.pan_tilt = true;
                cap.zoom = true;
                cap.speed_supported = true;
                return Ok(cap);
            }
            Err(e) if e.is_auth() || e.is_disconnected() => return Err(e),
            _ => {}
        }

        // 4. Fallback: ISAPI GET /ISAPI/PTZCtrl/channels/{idx}/capabilities via STDXMLConfig
        let start_dchan = self.snapshot().login.default_start_channel();
        let isapi_ch = if start_dchan > 1 && channel >= start_dchan {
            channel - start_dchan + 1
        } else {
            channel
        };
        let path = format!("/ISAPI/PTZCtrl/channels/{isapi_ch}/capabilities");
        match self.v99_request(CMD_STD_XML_CONFIG, &build_std_xml_get_body(&path)) {
            Ok(payload) if !payload.is_empty() => {
                let xml = String::from_utf8_lossy(&payload);
                let parsed = parse_ptz_ability_xml(&xml);
                if parsed.supported {
                    return Ok(parsed);
                }
            }
            Err(e) if e.is_auth() || e.is_disconnected() => return Err(e),
            _ => {}
        }

        Ok(cap)
    }

    /// Start or stop a PTZ movement / lens operation on `channel`.
    ///
    /// When `speed` is `Some(1..=7)`, sends `CMD_PTZ_WITH_SPEED` (`0x0003_0203`)
    /// and automatically falls back to speedless `CMD_PTZ` (`0x0003_0200`) if the
    /// device rejects `0x0003_0203` as unsupported (`status 7`).
    pub fn ptz_control(
        &self,
        channel: u32,
        cmd: crate::ptz::PtzCommand,
        stop: bool,
        speed: Option<u8>,
    ) -> Result<(), Error> {
        use crate::ptz::{build_ptz_body, build_ptz_speed_body, CMD_PTZ, CMD_PTZ_WITH_SPEED};

        if let Some(spd) = speed {
            let body = build_ptz_speed_body(channel, cmd, stop, spd);
            match self.v99_request(CMD_PTZ_WITH_SPEED, &body) {
                Ok(_) => return Ok(()),
                Err(Error::Protocol(msg)) if msg.contains("status 7 ") => {
                    // Older device doesn't implement 0x0003_0203: fall back to 0x0003_0200.
                }
                Err(e) => return Err(e),
            }
        }
        let body = build_ptz_body(channel, cmd, stop);
        self.v99_request(CMD_PTZ, &body)?;
        Ok(())
    }

    /// Save, clear, or recall a PTZ preset (`1..=300`) on `channel`.
    pub fn ptz_preset(
        &self,
        channel: u32,
        action: crate::ptz::PtzPresetAction,
        preset_index: u32,
    ) -> Result<(), Error> {
        use crate::ptz::{build_ptz_preset_body, CMD_PTZ};

        let body = build_ptz_preset_body(channel, action, preset_index);
        self.v99_request(CMD_PTZ, &body)?;
        Ok(())
    }

    /// Query the NVR's current local wall-clock time (`NET_DVR_GET_TIMECFG`, `0x0002_0500`).
    pub fn device_time(&self) -> Result<crate::playback::HikTime, Error> {
        let payload = self.v99_request(crate::playback::CMD_GET_TIME, &[])?;
        crate::playback::HikTime::from_be24(&payload)
            .ok_or_else(|| Error::Protocol(format!("malformed GET_TIMECFG payload ({} bytes)", payload.len())))
    }

    /// Query the earliest and latest recording timestamps on `channel`
    /// (`NET_DVR_InquiryRecordTimeSpan`, `0x0011_6107`).
    ///
    /// Returns `Ok(None)` if the channel has no recordings or does not report a valid span.
    pub fn record_time_span(
        &self,
        channel: u32,
    ) -> Result<Option<crate::playback::RecordTimeSpan>, Error> {
        let body = crate::playback::build_inquiry_record_time_span_body(channel);
        match self.v99_request(crate::playback::CMD_INQUIRY_RECORD_TIME_SPAN, &body) {
            Ok(payload) => Ok(crate::playback::parse_record_time_span_reply(&payload)),
            Err(Error::Protocol(_)) => Ok(None),
            Err(e) => Err(e),
        }
    }

    /// Search recorded video segments on `channel` within `[start, end]`
    /// (`NET_DVR_FindFile_V40`, `0x0011_1040`).
    ///
    /// Automatically retries once after a single-flight relogin if the session expired.
    pub fn find_records(
        &self,
        channel: u32,
        start: crate::playback::HikTime,
        end: crate::playback::HikTime,
    ) -> Result<Vec<crate::playback::RecordSegment>, Error> {
        self.inner.check_usable()?;
        let snap = self.snapshot();
        match self.find_records_once(&snap, channel, start, end) {
            Ok(segs) => Ok(segs),
            Err(first_err)
                if first_err.is_session_expired() || matches!(first_err, Error::Io(_)) =>
            {
                match self.relogin_if_stale(snap.generation) {
                    Ok(fresh) => self.find_records_once(&fresh, channel, start, end),
                    Err(e) if e.is_auth() || e.is_disconnected() => Err(e),
                    Err(_) => Err(first_err),
                }
            }
            Err(e) => Err(e),
        }
    }

    fn find_records_once(
        &self,
        snap: &SessionSnapshot,
        channel: u32,
        start: crate::playback::HikTime,
        end: crate::playback::HikTime,
    ) -> Result<Vec<crate::playback::RecordSegment>, Error> {
        let mut stream = connect_tcp(
            &snap.addr,
            self.inner.config.connect_timeout,
            self.inner.config.read_timeout.max(Duration::from_secs(10)),
        )?;
        crate::playback::run_find_files_on_stream(&mut stream, &snap.v99_auth, channel, start, end)
    }

    /// Return sorted unique day numbers (`1..=31`) in `(year, month)` that contain
    /// at least one recording on `channel`.
    pub fn find_recorded_days_in_month(
        &self,
        channel: u32,
        year: u32,
        month: u32,
    ) -> Result<Vec<u32>, Error> {
        let last_day = crate::playback::HikTime::days_in_month(year, month);
        let start = crate::playback::HikTime::day_start(year, month, 1);
        let end = crate::playback::HikTime::day_end(year, month, last_day);
        let segs = self.find_records(channel, start, end)?;
        let mut days = [false; 32];
        for seg in &segs {
            // Mark every day overlapped by [seg.start, seg.end] inside (year, month).
            let mut cur = crate::playback::HikTime::day_start(
                seg.start.year,
                seg.start.month,
                seg.start.day,
            );
            let seg_end_day =
                crate::playback::HikTime::day_start(seg.end.year, seg.end.month, seg.end.day);
            while cur <= seg_end_day {
                if cur.year == year && cur.month == month && (1..=31).contains(&cur.day) {
                    days[cur.day as usize] = true;
                }
                if cur.year > year || (cur.year == year && cur.month > month) {
                    break;
                }
                cur = cur.next_day();
            }
        }
        Ok((1..=31u32).filter(|&d| days[d as usize]).collect())
    }

    /// Open a dedicated TCP playback stream for `(channel, start..=end)`
    /// (`PlayBackByTime_V40`, `0x0003_0102` + `0x0003_0103`).
    pub fn open_playback_stream(
        &self,
        channel: u32,
        start: crate::playback::HikTime,
        end: crate::playback::HikTime,
    ) -> Result<crate::playback::OwnedPlaybackStream, Error> {
        self.open_playback_or_download_stream(channel, start, end, false)
    }

    /// Open a dedicated full-speed TCP clip download stream for `(channel, start..=end)`
    /// (`GetFileByTime_V40`, `0x0003_0102` download flag + `0x0003_0103`).
    pub fn open_download_stream(
        &self,
        channel: u32,
        start: crate::playback::HikTime,
        end: crate::playback::HikTime,
    ) -> Result<crate::playback::OwnedPlaybackStream, Error> {
        self.open_playback_or_download_stream(channel, start, end, true)
    }

    /// Download a recorded clip for `(channel, start..=end)` directly to `path` as either
    /// a standard playable `.mp4` or raw MPEG-PS `.mpg`.
    #[allow(clippy::too_many_arguments)]
    pub fn download_clip<F>(
        &self,
        channel: u32,
        start: crate::playback::HikTime,
        end: crate::playback::HikTime,
        path: &std::path::Path,
        format: crate::playback::DownloadFormat,
        cancel: Option<&Arc<AtomicBool>>,
        on_progress: F,
    ) -> Result<crate::playback::DownloadStats, Error>
    where
        F: FnMut(crate::playback::DownloadProgress),
    {
        let mut pb = self.open_download_stream(channel, start, end)?;
        crate::playback::write_playback_stream_to_file(&mut pb, path, format, cancel, on_progress)
    }

    fn open_playback_or_download_stream(
        &self,
        channel: u32,
        start: crate::playback::HikTime,
        end: crate::playback::HikTime,
        is_download: bool,
    ) -> Result<crate::playback::OwnedPlaybackStream, Error> {
        self.inner.check_usable()?;
        let snap = self.snapshot();
        match self.open_playback_once(&snap, channel, start, end, is_download) {
            Ok(pb) => Ok(pb),
            Err(first_err)
                if first_err.is_session_expired() || matches!(first_err, Error::Io(_)) =>
            {
                match self.relogin_if_stale(snap.generation) {
                    Ok(fresh) => self.open_playback_once(&fresh, channel, start, end, is_download),
                    Err(e) if e.is_auth() || e.is_disconnected() => Err(e),
                    Err(_) => Err(first_err),
                }
            }
            Err(e) => Err(e),
        }
    }

    fn open_playback_once(
        &self,
        snap: &SessionSnapshot,
        channel: u32,
        start: crate::playback::HikTime,
        end: crate::playback::HikTime,
        is_download: bool,
    ) -> Result<crate::playback::OwnedPlaybackStream, Error> {
        let read_timeout = self.inner.config.read_timeout.max(Duration::from_secs(10));
        let mut stream = connect_tcp(&snap.addr, self.inner.config.connect_timeout, read_timeout)?;

        // 1. Send PlayBackByTime / GetFileByTime (0x0003_0102)
        let req = crate::playback::build_playback_by_time_request(
            &snap.v99_auth,
            channel,
            start,
            end,
            is_download,
        );
        stream.write_all(&req)?;

        // Read 44-byte (or 16-byte error) ACK.
        let mut len_buf = [0u8; 4];
        stream.read_exact(&mut len_buf)?;
        let ack_len = u32::from_be_bytes(len_buf) as usize;
        if !(16..=4096).contains(&ack_len) {
            return Err(Error::Protocol(format!(
                "unexpected playback ACK length {ack_len}"
            )));
        }
        let mut ack = vec![0u8; ack_len];
        ack[0..4].copy_from_slice(&len_buf);
        stream.read_exact(&mut ack[4..])?;
        let status = u32::from_be_bytes([ack[8], ack[9], ack[10], ack[11]]);
        if status != 1 {
            let msg = format!(
                "playback open rejected with status {status} (0x{status:08x}: {})",
                crate::proto::login::describe_status(status)
            );
            if is_session_expired_status(status) {
                return Err(Error::SessionExpired(msg));
            }
            return Err(Error::Protocol(msg));
        }

        // 2. Send PLAYSTART (0x0003_0103)
        let start_req = crate::playback::build_playback_start_request(&snap.v99_auth);
        stream.write_all(&start_req)?;

        // Switch socket to short poll slices so cancel_handle wakes cleanly.
        let poll_slice = read_timeout
            .min(MAX_SOCKET_POLL_SLICE)
            .max(Duration::from_millis(1));
        stream.set_read_timeout(Some(poll_slice))?;

        let cloned = stream.try_clone()?;
        let cancel = StreamCancelHandle {
            cancelled: Arc::new(AtomicBool::new(false)),
            socket: Arc::new(Mutex::new(Some(cloned))),
        };
        {
            let mut active = self
                .inner
                .active_streams
                .lock()
                .expect("active_streams lock poisoned");
            active.retain(|h| !h.is_cancelled());
            if self.inner.disconnected.load(Ordering::SeqCst) {
                cancel.cancel();
                return Err(Error::Disconnected("session disconnected".into()));
            }
            active.push(cancel.clone());
        }

        Ok(crate::playback::OwnedPlaybackStream::new(
            stream,
            cancel,
            read_timeout,
            channel,
            start,
            end,
        ))
    }

    /// Open a brand-new dedicated TCP connection for `(channel, stream_type)` and
    /// send the 44-byte preview request using the current session snapshot.
    pub fn open_channel_stream(
        &self,
        channel: u32,
        stream_type: StreamType,
        codec: Option<Codec>,
    ) -> Result<OwnedMediaStream, Error> {
        self.inner.check_usable()?;
        let snap = self.snapshot();
        let read_timeout = self.inner.config.read_timeout;
        let poll_slice = read_timeout.min(MAX_SOCKET_POLL_SLICE).max(Duration::from_millis(1));
        let mut stream = connect_tcp(
            &snap.addr,
            self.inner.config.connect_timeout,
            poll_slice,
        )?;
        let req = build_stream_request_v99(&snap.v99_auth, channel, stream_type.as_u32());
        stream.write_all(&req)?;

        let cloned = stream.try_clone()?;
        let cancel = StreamCancelHandle {
            cancelled: Arc::new(AtomicBool::new(false)),
            socket: Arc::new(Mutex::new(Some(cloned))),
        };

        // Register stream handle so NvrSession::disconnect() immediately cancels it.
        {
            let mut active = self
                .inner
                .active_streams
                .lock()
                .expect("active_streams lock poisoned");
            active.retain(|h| !h.is_cancelled());
            if self.inner.disconnected.load(Ordering::SeqCst) {
                cancel.cancel();
                return Err(Error::Disconnected("session disconnected".into()));
            }
            active.push(cancel.clone());
        }

        Ok(OwnedMediaStream {
            stream,
            cancel,
            read_timeout,
            heartbeat_interval: self.inner.config.stream_heartbeat_interval,
            channel,
            stream_type,
            session_generation: snap.generation,
            v99_auth: snap.v99_auth,
            last_heartbeat: Instant::now(),
            read_buf: vec![0u8; 65536],
            parser: StreamParser::new(),
            media_header: None,
            codec,
            assembler: codec.map(AccessUnitAssembler::new),
            sniff_buf: Vec::new(),
            pending_aus: VecDeque::new(),
            pending_audio: VecDeque::new(),
            packets_rx: 0,
            audio_packets_rx: 0,
            bytes_rx: 0,
            first_rx: Vec::new(),
        })
    }
}

/// Maximum buffered audio frames per [`OwnedMediaStream`] when the caller does
/// not drain audio (caps memory at ~2.5s of audio).
const MAX_PENDING_AUDIO_FRAMES: usize = 64;

/// Independent, owned TCP media stream for a single NVR channel.
pub struct OwnedMediaStream {
    stream: TcpStream,
    cancel: StreamCancelHandle,
    read_timeout: Duration,
    heartbeat_interval: Duration,
    channel: u32,
    stream_type: StreamType,
    session_generation: u64,
    v99_auth: V99SessionAuth,
    last_heartbeat: Instant,
    read_buf: Vec<u8>,
    parser: StreamParser,
    media_header: Option<MediaInfo>,
    codec: Option<Codec>,
    assembler: Option<AccessUnitAssembler>,
    sniff_buf: Vec<OwnedRtp>,
    pending_aus: VecDeque<AccessUnit>,
    pending_audio: VecDeque<AudioFrame>,
    packets_rx: u64,
    audio_packets_rx: u64,
    bytes_rx: u64,
    first_rx: Vec<u8>,
}

impl OwnedMediaStream {
    pub fn cancel_handle(&self) -> StreamCancelHandle {
        self.cancel.clone()
    }

    /// Immediately disconnect/cancel this media stream and shut down its TCP socket.
    pub fn disconnect(&self) {
        self.cancel.cancel();
    }

    pub fn channel(&self) -> u32 {
        self.channel
    }

    pub fn stream_type(&self) -> StreamType {
        self.stream_type
    }

    pub fn session_generation(&self) -> u64 {
        self.session_generation
    }

    pub fn detect_codec(&self) -> Option<Codec> {
        self.codec
            .or_else(|| self.assembler.as_ref().map(|a| a.codec()))
    }

    pub fn media_header(&self) -> Option<&MediaInfo> {
        self.media_header.as_ref()
    }

    /// Audio format parsed from the stream's `IMKH` header, once received.
    pub fn audio_info(&self) -> Option<AudioInfo> {
        self.media_header.as_ref().and_then(|m| m.audio_info)
    }

    pub fn packets_rx(&self) -> u64 {
        self.packets_rx
    }

    /// Total audio RTP packets received on this media stream.
    pub fn audio_packets_rx(&self) -> u64 {
        self.audio_packets_rx
    }

    pub fn bytes_rx(&self) -> u64 {
        self.bytes_rx
    }

    /// Drain all audio frames extracted since the last call into `out`.
    pub fn drain_audio_frames(&mut self, out: &mut Vec<AudioFrame>) {
        out.extend(self.pending_audio.drain(..));
    }

    /// Pop the next extracted [`AudioFrame`] without blocking, if any.
    pub fn try_pop_audio(&mut self) -> Option<AudioFrame> {
        self.pending_audio.pop_front()
    }

    /// Read from the socket until the next complete Annex-B [`AccessUnit`] is ready.
    pub fn next_access_unit(&mut self) -> Result<AccessUnit, Error> {
        if self.cancel.is_cancelled() {
            return Err(cancelled_error());
        }
        if let Some(au) = self.pending_aus.pop_front() {
            return Ok(au);
        }

        let mut emitted = Vec::with_capacity(4);
        let mut last_rx = Instant::now();
        loop {
            if self.cancel.is_cancelled() {
                return Err(cancelled_error());
            }

            if self.media_header.is_some()
                && self.last_heartbeat.elapsed() >= self.heartbeat_interval
            {
                let hb = build_preview_heartbeat(&self.v99_auth);
                if let Err(e) = self.stream.write_all(&hb) {
                    if self.cancel.is_cancelled() {
                        return Err(cancelled_error());
                    }
                    if e.kind() != io::ErrorKind::WouldBlock
                        && e.kind() != io::ErrorKind::TimedOut
                        && e.kind() != io::ErrorKind::Interrupted
                    {
                        return Err(Error::Io(e));
                    }
                }
                self.last_heartbeat = Instant::now();
            }

            let n = match self.stream.read(&mut self.read_buf) {
                Ok(n) => {
                    if self.cancel.is_cancelled() {
                        return Err(cancelled_error());
                    }
                    n
                }
                Err(e)
                    if e.kind() == io::ErrorKind::WouldBlock
                        || e.kind() == io::ErrorKind::TimedOut
                        || e.kind() == io::ErrorKind::Interrupted =>
                {
                    if self.cancel.is_cancelled() {
                        return Err(cancelled_error());
                    }
                    if last_rx.elapsed() >= self.read_timeout {
                        return Err(Error::Io(io::Error::new(
                            io::ErrorKind::TimedOut,
                            "media stream read timed out",
                        )));
                    }
                    continue;
                }
                Err(e) => {
                    if self.cancel.is_cancelled() {
                        return Err(cancelled_error());
                    }
                    return Err(Error::Io(e));
                }
            };

            if n == 0 {
                if self.cancel.is_cancelled() {
                    return Err(cancelled_error());
                }
                if let Some(asm) = self.assembler.as_mut() {
                    emitted.clear();
                    asm.flush(&mut emitted);
                    self.pending_aus.extend(emitted.drain(..));
                    if let Some(au) = self.pending_aus.pop_front() {
                        return Ok(au);
                    }
                }
                if let Some(status) = parse_error_reply(&self.first_rx) {
                    if is_session_expired_status(status) {
                        return Err(Error::SessionExpired(self.describe_close()));
                    }
                }
                return Err(Error::Protocol(self.describe_close()));
            }

            last_rx = Instant::now();
            self.bytes_rx += n as u64;
            if self.first_rx.len() < 64 {
                let take = (64 - self.first_rx.len()).min(n);
                self.first_rx.extend_from_slice(&self.read_buf[..take]);
                if std::env::var("HIK_DEBUG").is_ok() {
                    let hex_str: String = self
                        .first_rx
                        .iter()
                        .map(|b| format!("{:02x}", b))
                        .collect();
                    eprintln!(
                        "STREAM ch={} st={} rx={} first({}B)={}",
                        self.channel,
                        self.stream_type,
                        self.bytes_rx,
                        self.first_rx.len(),
                        hex_str
                    );
                }
            }
            // Detect an immediate 16-byte or 64-byte command rejection frame from the NVR:
            //   16B: u32 BE 16 | u32 BE csum(=status) | u32 BE status(!=1) | u32 0
            //   64B: u32 BE 64 | u32 BE csum(=status) | u32 BE status(!=1) | zeros (no IMKH)
            if self.media_header.is_none()
                && self.packets_rx == 0
                && (self.bytes_rx == 16 || self.bytes_rx == 64)
            {
                if let Some(status) = parse_error_reply(&self.first_rx) {
                    let msg = format!(
                        "device rejected stream request (ch={} {}, status={} 0x{:08x}: {})",
                        self.channel,
                        self.stream_type,
                        status,
                        status,
                        crate::proto::login::describe_status(status)
                    );
                    if is_session_expired_status(status) {
                        return Err(Error::SessionExpired(msg));
                    }
                    return Err(Error::Protocol(msg));
                }
            }

            let media_header = &mut self.media_header;
            let packets_rx = &mut self.packets_rx;
            let audio_packets_rx = &mut self.audio_packets_rx;
            let assembler = &mut self.assembler;
            let codec = &mut self.codec;
            let sniff_buf = &mut self.sniff_buf;
            let pending_aus = &mut self.pending_aus;
            let pending_audio = &mut self.pending_audio;
            let mut audio_emitted = Vec::new();

            self.parser.feed_slices(&self.read_buf[..n], |ev| match ev {
                StreamSlice::MediaHeader(m) => {
                    *media_header = Some(m);
                }
                StreamSlice::Rtp(p) => {
                    if p.payload.is_empty() {
                        return;
                    }
                    if is_audio_rtp_pt(p.payload_type) {
                        *audio_packets_rx += 1;
                        let hdr_hint = media_header.as_ref().and_then(|m| m.audio_info);
                        audio_emitted.clear();
                        extract_audio_frames(
                            p.payload_type,
                            p.timestamp,
                            p.payload,
                            hdr_hint,
                            &mut audio_emitted,
                        );
                        for af in audio_emitted.drain(..) {
                            if pending_audio.len() >= MAX_PENDING_AUDIO_FRAMES {
                                pending_audio.pop_front();
                            }
                            pending_audio.push_back(af);
                        }
                        return;
                    }
                    if !is_video_rtp_pt(p.payload_type) {
                        return;
                    }
                    *packets_rx += 1;
                    if let Some(asm) = assembler.as_mut() {
                        emitted.clear();
                        asm.push_rtp(p.timestamp, p.marker, p.payload, &mut emitted);
                        pending_aus.extend(emitted.drain(..));
                    } else {
                        let detected = Codec::sniff(p.payload);
                        if sniff_buf.len() >= MAX_SNIFF_PACKETS {
                            sniff_buf.remove(0);
                        }
                        sniff_buf.push(OwnedRtp {
                            sequence: p.sequence,
                            timestamp: p.timestamp,
                            payload_type: p.payload_type,
                            marker: p.marker,
                            ssrc: p.ssrc,
                            payload: p.payload.to_vec(),
                        });
                        if let Some(c) = detected {
                            *codec = Some(c);
                            let mut asm = AccessUnitAssembler::new(c);
                            emitted.clear();
                            for buffered in sniff_buf.drain(..) {
                                asm.push_rtp(
                                    buffered.timestamp,
                                    buffered.marker,
                                    &buffered.payload,
                                    &mut emitted,
                                );
                            }
                            *assembler = Some(asm);
                            pending_aus.extend(emitted.drain(..));
                        }
                    }
                }
            });

            if let Some(au) = self.pending_aus.pop_front() {
                return Ok(au);
            }
        }
    }

    /// Convenience wrapper returning `(AccessUnit, total_packets_rx, total_bytes_rx)`.
    pub fn next_access_unit_with_stats(&mut self) -> Result<(AccessUnit, u64, u64), Error> {
        let au = self.next_access_unit()?;
        Ok((au, self.packets_rx, self.bytes_rx))
    }

    fn describe_close(&self) -> String {
        if self.bytes_rx == 0 {
            return format!(
                "media connection closed (ch={} {}, 0 bytes received)",
                self.channel, self.stream_type
            );
        }
        if let Some(status) = parse_error_reply(&self.first_rx) {
            return format!(
                "media connection closed (ch={} {}, device reply status={} 0x{:08x}: {})",
                self.channel,
                self.stream_type,
                status,
                status,
                crate::proto::login::describe_status(status)
            );
        }
        let preview_len = self.first_rx.len().min(24);
        let hex_preview: String = self.first_rx[..preview_len]
            .iter()
            .map(|b| format!("{:02x}", b))
            .collect();
        format!(
            "media connection closed (ch={} {}, rx={}B, imkh={}, rtp={}, codec={:?}, head={})",
            self.channel,
            self.stream_type,
            self.bytes_rx,
            self.media_header.is_some(),
            self.packets_rx,
            self.detect_codec(),
            hex_preview
        )
    }
}

impl Drop for OwnedMediaStream {
    fn drop(&mut self) {
        self.cancel.cancel();
        let _ = self.stream.shutdown(Shutdown::Both);
    }
}

fn cancelled_error() -> Error {
    Error::Disconnected("stream cancelled".into())
}

/// Detect a 16-byte or 64-byte Hikvision error reply (`status != 1`, no `IMKH`).
fn parse_error_reply(buf: &[u8]) -> Option<u32> {
    if buf.len() < 16 {
        return None;
    }
    let len = u32::from_be_bytes([buf[0], buf[1], buf[2], buf[3]]);
    if len != 16 && len != 64 {
        return None;
    }
    if buf.windows(4).any(|w| w == b"IMKH") {
        return None;
    }
    let field4 = u32::from_be_bytes([buf[4], buf[5], buf[6], buf[7]]);
    let status = u32::from_be_bytes([buf[8], buf[9], buf[10], buf[11]]);
    if status == 1 {
        return None;
    }
    let magic = u16::from_le_bytes([buf[14], buf[15]]);
    let tail_zero = buf[12..16] == [0, 0, 0, 0];
    let tail_sum: u32 = buf[8..buf.len().min(len as usize)]
        .iter()
        .map(|&b| b as u32)
        .sum();
    if magic == crate::proto::frame::MAGIC || (tail_zero && field4 == tail_sum) {
        Some(status)
    } else {
        None
    }
}

fn connect_tcp(
    addr: &str,
    connect_timeout: Duration,
    read_timeout: Duration,
) -> Result<TcpStream, Error> {
    let mut addrs = addr.to_socket_addrs()?;
    let first = addrs.next().ok_or_else(|| {
        Error::Io(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("could not resolve address: {addr}"),
        ))
    })?;

    let stream = match TcpStream::connect_timeout(&first, connect_timeout) {
        Ok(s) => s,
        Err(first_err) => {
            let mut last_err = first_err;
            let mut connected = None;
            for sa in addrs {
                match TcpStream::connect_timeout(&sa, connect_timeout) {
                    Ok(s) => {
                        connected = Some(s);
                        break;
                    }
                    Err(err) => last_err = err,
                }
            }
            match connected {
                Some(s) => s,
                None => return Err(Error::Io(last_err)),
            }
        }
    };

    stream.set_nodelay(true)?;
    stream.set_read_timeout(Some(read_timeout))?;
    stream.set_write_timeout(Some(connect_timeout))?;
    Ok(stream)
}

fn do_nvr_login(
    config: &NvrConfig,
    username: &str,
    password: &str,
) -> Result<(TcpStream, V99SessionAuth, LoginResult), Error> {
    let mut stream = connect_tcp(&config.addr, config.connect_timeout, config.read_timeout)?;
    let mut pending = Vec::new();
    let (v99_auth, login, _random) = perform_login_on_stream(
        &mut stream,
        &mut pending,
        username,
        password,
        &config.login_options,
    )?;
    Ok((stream, v99_auth, login))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::AudioCodec;
    use crate::proto::stream::{CHUNK_TYPE_STREAM, MEDIA_MAGIC};
    use std::net::TcpListener;
    use std::thread;

    fn make_chunk(pt: u8, seq: u16, ts: u32, marker: bool, payload: &[u8]) -> Vec<u8> {
        let total = (4 + 12 + payload.len()) as u16;
        let mut v = Vec::with_capacity(total as usize);
        v.push(CHUNK_TYPE_STREAM);
        v.push(0x00);
        v.extend_from_slice(&total.to_le_bytes());
        v.push(0x80);
        v.push(if marker { 0x80 | pt } else { pt });
        v.extend_from_slice(&seq.to_be_bytes());
        v.extend_from_slice(&ts.to_be_bytes());
        v.extend_from_slice(&0x5566_7788u32.to_be_bytes());
        v.extend_from_slice(payload);
        v
    }

    #[test]
    fn owned_media_stream_filters_audio_pt8_and_metadata_pt112_mid_h265_keyframe() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        let addr = listener.local_addr().unwrap();

        let srv = thread::spawn(move || {
            let (mut s, _) = listener.accept().expect("accept");
            // 64-byte IMKH header
            let mut hdr = vec![0u8; 64];
            hdr[0..4].copy_from_slice(&64u32.to_be_bytes());
            hdr[4..8].copy_from_slice(&0x034eu32.to_be_bytes());
            hdr[8..12].copy_from_slice(&1u32.to_be_bytes());
            hdr[16..20].copy_from_slice(&40u32.to_be_bytes());
            hdr[20..24].copy_from_slice(MEDIA_MAGIC);
            s.write_all(&hdr).unwrap();

            let mut wire = Vec::new();
            // 1. Leading G.711 A-law audio (pt=8) whose first byte 0x65 mimics H.264 IDR!
            wire.extend_from_slice(&make_chunk(8, 100, 1_230_592_480, true, &[0x65, 0x88, 0x84, 0x00]));
            // 2. Leading empty Hikvision metadata (pt=112)
            wire.extend_from_slice(&make_chunk(112, 200, 90_000, true, &[]));
            // 3. H.265 VPS, SPS, PPS + fragmented IDR_W_RADL with interleaved audio pt=8 and Hikvision 0x26 cont byte
            wire.extend_from_slice(&make_chunk(96, 1, 90_000, false, &[0x40, 0x01, 0x0c, 0x01]));
            wire.extend_from_slice(&make_chunk(96, 2, 90_000, false, &[0x42, 0x01, 0x01, 0x01]));
            wire.extend_from_slice(&make_chunk(96, 3, 90_000, false, &[0x44, 0x01, 0xc0, 0xf2]));
            wire.extend_from_slice(&make_chunk(96, 4, 90_000, false, &[0x62, 0x01, 0x93, 0xaa, 0xbb]));
            // Interleaved G.711 audio packet with different timestamp and marker=true mid-FU!
            wire.extend_from_slice(&make_chunk(8, 101, 1_230_592_800, true, &[0x67, 0x42, 0xc0, 0x1f]));
            // Hikvision firmware continuation packet (fu_hdr = 0x26 = 19 << 1)
            wire.extend_from_slice(&make_chunk(96, 5, 90_000, false, &[0x62, 0x01, 0x26, 0xcc, 0xdd]));
            // FU end packet (E=1, marker=true)
            wire.extend_from_slice(&make_chunk(96, 6, 90_000, true, &[0x62, 0x01, 0x53, 0xee]));
            s.write_all(&wire).unwrap();
            let _ = s.shutdown(Shutdown::Write);
        });

        let sock = TcpStream::connect(addr).expect("connect");
        sock.set_read_timeout(Some(Duration::from_millis(50))).unwrap();
        let cancel = StreamCancelHandle {
            cancelled: Arc::new(AtomicBool::new(false)),
            socket: Arc::new(Mutex::new(Some(sock.try_clone().unwrap()))),
        };
        let mut media = OwnedMediaStream {
            stream: sock,
            cancel,
            read_timeout: Duration::from_secs(2),
            heartbeat_interval: PREVIEW_HEARTBEAT_INTERVAL,
            channel: 43,
            stream_type: StreamType::Sub,
            session_generation: 1,
            v99_auth: V99SessionAuth::from_login(1, 1, 1, &[], false),
            last_heartbeat: Instant::now(),
            read_buf: vec![0u8; 65536],
            parser: StreamParser::new(),
            media_header: None,
            codec: None,
            assembler: None,
            sniff_buf: Vec::new(),
            pending_aus: VecDeque::new(),
            pending_audio: VecDeque::new(),
            packets_rx: 0,
            audio_packets_rx: 0,
            bytes_rx: 0,
            first_rx: Vec::new(),
        };

        let au = media.next_access_unit().expect("assemble intact H.265 keyframe");
        assert_eq!(au.codec, Codec::H265, "pt=8 audio must not cause false H.264 sniff");
        assert!(au.is_keyframe, "interleaved pt=8 audio must not tear fragmented IDR");
        assert_eq!(media.packets_rx(), 6, "only the 6 video pt=96 packets should be counted");
        assert_eq!(media.audio_packets_rx(), 2, "both interleaved pt=8 audio packets should be extracted");
        let a1 = media.try_pop_audio().expect("first pt=8 audio frame");
        assert_eq!(a1.codec, AudioCodec::G711Alaw);
        assert_eq!(a1.sample_rate, 8000);
        assert_eq!(a1.channels, 1);
        assert_eq!(a1.payload, vec![0x65, 0x88, 0x84, 0x00]);
        let a2 = media.try_pop_audio().expect("second pt=8 audio frame");
        assert_eq!(a2.codec, AudioCodec::G711Alaw);
        assert_eq!(a2.payload, vec![0x67, 0x42, 0xc0, 0x1f]);
        assert!(media.try_pop_audio().is_none());
        // Verify reconstructed IDR NAL contains all 3 FU fragments: 0xaa 0xbb 0xcc 0xdd 0xee
        assert!(
            au.data.windows(7).any(|w| w == [0x26, 0x01, 0xaa, 0xbb, 0xcc, 0xdd, 0xee]),
            "reassembled H.265 IDR payload missing bytes: {:02x?}",
            au.data
        );
        let _ = srv.join();
    }
}
