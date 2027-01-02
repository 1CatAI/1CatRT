// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Control-plane stream abstraction supporting both TCP (multi-node) and Unix Domain Sockets
//! (same-host low-latency transport selected via `--pp-master unix://<path>`).

use std::io::{self, Read, Write};
#[cfg(unix)]
use std::net::{IpAddr, Ipv4Addr};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};
#[cfg(unix)]
use std::os::unix::fs::{DirBuilderExt, PermissionsExt};
#[cfg(unix)]
use std::os::unix::net::{UnixListener, UnixStream};
#[cfg(unix)]
use std::path::{Path, PathBuf};
use std::time::Duration;
#[cfg(unix)]
use std::time::Instant;

use anyhow::{Context, Result, bail};

use super::wire::parse_master_port;

/// Prefix for Unix Domain Socket `--pp-master` addresses (`unix:///path/to/socket.sock`).
pub(super) const UNIX_SCHEME: &str = "unix://";

/// Extracts the filesystem path when `master` uses the `unix://` scheme.
#[inline]
pub(super) fn parse_unix_master_path(master: Option<&str>) -> Option<&str> {
    let raw = master?.trim();
    raw.strip_prefix(UNIX_SCHEME).filter(|p| !p.is_empty())
}

#[cfg(unix)]
fn prepare_secure_uds_bind(path: &Path) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
        && !parent.exists()
    {
        let mut builder = std::fs::DirBuilder::new();
        builder.recursive(true).mode(0o700);
        builder.create(parent).with_context(|| {
            format!(
                "failed to create private UDS directory {}",
                parent.display()
            )
        })?;
    }
    if path.exists() {
        match UnixStream::connect(path) {
            Ok(_) => {
                bail!(
                    "PP master Unix socket {} is already active (refusing to unlink live socket)",
                    path.display()
                );
            }
            Err(e)
                if matches!(
                    e.kind(),
                    io::ErrorKind::ConnectionRefused | io::ErrorKind::NotFound
                ) =>
            {
                std::fs::remove_file(path).with_context(|| {
                    format!("failed to remove stale PP master socket {}", path.display())
                })?;
            }
            Err(e) => {
                bail!(
                    "cannot probe existing PP master Unix socket {}: {e}",
                    path.display()
                );
            }
        }
    }
    Ok(())
}

pub(super) enum PeerListener {
    Tcp(TcpListener),
    #[cfg(unix)]
    Unix {
        listener: UnixListener,
        path: PathBuf,
    },
}

impl PeerListener {
    pub(super) fn bind(master: Option<&str>) -> Result<(Self, String)> {
        if let Some(uds_path) = parse_unix_master_path(master) {
            #[cfg(unix)]
            {
                let path = PathBuf::from(uds_path);
                prepare_secure_uds_bind(&path)?;
                let listener = UnixListener::bind(&path).with_context(|| {
                    format!(
                        "Stage 0 failed to bind PP master Unix socket {}",
                        path.display()
                    )
                })?;
                std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600))
                    .with_context(|| {
                        format!(
                            "failed to set 0600 permissions on PP master Unix socket {}",
                            path.display()
                        )
                    })?;
                let label = format!("{UNIX_SCHEME}{}", path.display());
                return Ok((Self::Unix { listener, path }, label));
            }
            #[cfg(not(unix))]
            {
                bail!("unix:// PP master transport ({uds_path}) is only supported on Unix");
            }
        }
        let bind_port = parse_master_port(master)?;
        let bind_addr = format!("0.0.0.0:{bind_port}");
        let listener = TcpListener::bind(&bind_addr)
            .with_context(|| format!("Stage 0 failed to bind PP master TCP socket {bind_addr}"))?;
        Ok((Self::Tcp(listener), bind_addr))
    }

    pub(super) fn accept(&self) -> Result<(PeerStream, SocketAddr)> {
        match self {
            Self::Tcp(l) => {
                let (sock, addr) = l.accept()?;
                let _ = sock.set_nodelay(true);
                Ok((PeerStream::Tcp(sock), addr))
            }
            #[cfg(unix)]
            Self::Unix { listener, .. } => {
                let (sock, _) = listener.accept()?;
                let loopback = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0);
                Ok((PeerStream::Unix(sock), loopback))
            }
        }
    }
}

impl Drop for PeerListener {
    fn drop(&mut self) {
        #[cfg(unix)]
        if let Self::Unix { path, .. } = self {
            let _ = std::fs::remove_file(path);
        }
    }
}

pub(super) enum PeerStream {
    Tcp(TcpStream),
    #[cfg(unix)]
    Unix(UnixStream),
}

impl From<TcpStream> for PeerStream {
    fn from(s: TcpStream) -> Self {
        Self::Tcp(s)
    }
}

impl PeerStream {
    pub(super) fn connect_with_retry(addr_str: &str, timeout: Duration) -> Result<Self> {
        if let Some(uds_path) = parse_unix_master_path(Some(addr_str)) {
            #[cfg(unix)]
            {
                let path = Path::new(uds_path);
                let deadline = Instant::now() + timeout;
                loop {
                    match UnixStream::connect(path) {
                        Ok(sock) => return Ok(Self::Unix(sock)),
                        Err(e) => {
                            if Instant::now() >= deadline {
                                bail!(
                                    "failed to connect to PP master Unix socket {} within {:?}: {e}",
                                    path.display(),
                                    timeout
                                );
                            }
                            std::thread::sleep(Duration::from_millis(50));
                        }
                    }
                }
            }
            #[cfg(not(unix))]
            {
                bail!("unix:// PP master transport ({uds_path}) is only supported on Unix");
            }
        }
        let sock = super::wire::connect_with_retry(addr_str, timeout)?;
        let _ = sock.set_nodelay(true);
        Ok(Self::Tcp(sock))
    }

    pub(super) fn set_read_timeout(&self, dur: Option<Duration>) -> io::Result<()> {
        match self {
            Self::Tcp(s) => s.set_read_timeout(dur),
            #[cfg(unix)]
            Self::Unix(s) => s.set_read_timeout(dur),
        }
    }

    pub(super) fn set_write_timeout(&self, dur: Option<Duration>) -> io::Result<()> {
        match self {
            Self::Tcp(s) => s.set_write_timeout(dur),
            #[cfg(unix)]
            Self::Unix(s) => s.set_write_timeout(dur),
        }
    }

    pub(super) fn shutdown(&self, how: Shutdown) -> io::Result<()> {
        match self {
            Self::Tcp(s) => s.shutdown(how),
            #[cfg(unix)]
            Self::Unix(s) => s.shutdown(how),
        }
    }

    pub(super) fn try_clone(&self) -> io::Result<Self> {
        match self {
            Self::Tcp(s) => s.try_clone().map(Self::Tcp),
            #[cfg(unix)]
            Self::Unix(s) => s.try_clone().map(Self::Unix),
        }
    }

    pub(super) fn as_tcp(&self) -> Option<&TcpStream> {
        match self {
            Self::Tcp(s) => Some(s),
            #[cfg(unix)]
            Self::Unix(_) => None,
        }
    }

    pub(super) fn is_ipv6(&self) -> bool {
        match self {
            Self::Tcp(s) => s.local_addr().is_ok_and(|a| a.is_ipv6()),
            #[cfg(unix)]
            Self::Unix(_) => false,
        }
    }
}

impl Read for PeerStream {
    #[inline]
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            Self::Tcp(s) => s.read(buf),
            #[cfg(unix)]
            Self::Unix(s) => s.read(buf),
        }
    }
}

impl Write for PeerStream {
    #[inline]
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        match self {
            Self::Tcp(s) => s.write(buf),
            #[cfg(unix)]
            Self::Unix(s) => s.write(buf),
        }
    }

    #[inline]
    fn flush(&mut self) -> io::Result<()> {
        match self {
            Self::Tcp(s) => s.flush(),
            #[cfg(unix)]
            Self::Unix(s) => s.flush(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_unix_master_scheme() {
        assert_eq!(
            parse_unix_master_path(Some("unix:///tmp/onecat/pp.sock")),
            Some("/tmp/onecat/pp.sock")
        );
        assert_eq!(parse_unix_master_path(Some("127.0.0.1:29500")), None);
        assert_eq!(parse_unix_master_path(Some("unix://")), None);
        assert_eq!(parse_unix_master_path(None), None);
    }

    #[cfg(unix)]
    #[test]
    fn uds_peer_stream_roundtrips_frames() -> Result<()> {
        use crate::pp_worker::wire::{TAG_HELLO, read_frame, write_frame};
        let (a, b) = UnixStream::pair()?;
        let mut s1 = PeerStream::Unix(a);
        let mut s2 = PeerStream::Unix(b);
        write_frame(&mut s1, TAG_HELLO, b"pp-uds-ok")?;
        let (tag, payload) = read_frame(&mut s2)?;
        assert_eq!(tag, TAG_HELLO);
        assert_eq!(payload, b"pp-uds-ok");
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn uds_bind_sets_0600_and_refuses_live_socket() -> Result<()> {
        let dir = std::env::temp_dir().join(format!(
            "onecat-uds-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        let sock_path = dir.join("pp.sock");
        let addr = format!("unix://{}", sock_path.display());

        let (listener, label) = PeerListener::bind(Some(&addr))?;
        assert_eq!(label, addr);
        let mode = std::fs::metadata(&sock_path)?.permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);

        let dup = PeerListener::bind(Some(&addr));
        assert!(dup.is_err(), "expected error when UDS socket is live");
        assert!(sock_path.exists(), "live socket must not be unlinked");

        drop(listener);
        assert!(!sock_path.exists(), "socket must be cleaned up on drop");
        let _ = std::fs::remove_dir(&dir);
        Ok(())
    }
}
