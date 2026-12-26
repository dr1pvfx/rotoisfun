use anyhow::{Context, Result, ensure};
use reqwest::{
    Url,
    blocking::{Client, RequestBuilder, multipart},
    header::{AUTHORIZATION, HeaderMap, HeaderName, HeaderValue},
};
use std::{
    io::Read,
    net::{Ipv4Addr, Ipv6Addr, SocketAddr},
    time::{Duration, Instant},
};

/// Build in the synchronous assist worker only, after validating options.
pub(super) fn client(token_env: Option<&str>, token_header: Option<&str>) -> Result<Client> {
    let mut headers = HeaderMap::new();
    if let Some(var) = token_env {
        let token = std::env::var(var).with_context(|| format!("set {var} for this backend"))?;
        ensure!(!token.trim().is_empty(), "backend token is empty");
        let (header, mut value) = match token_header {
            Some(name) => (
                HeaderName::from_bytes(name.as_bytes())?,
                HeaderValue::from_str(&token)?,
            ),
            None => (
                AUTHORIZATION,
                HeaderValue::from_str(&format!("Bearer {token}"))?,
            ),
        };
        value.set_sensitive(true);
        headers.insert(header, value);
    }
    Ok(Client::builder()
        .no_proxy()
        .resolve_to_addrs(
            "localhost",
            &[
                SocketAddr::new(Ipv4Addr::LOCALHOST.into(), 0),
                SocketAddr::new(Ipv6Addr::LOCALHOST.into(), 0),
            ],
        )
        .redirect(reqwest::redirect::Policy::none())
        .retry(reqwest::retry::never())
        .default_headers(headers)
        .build()?)
}

pub(super) fn image(png: Vec<u8>) -> Result<multipart::Part> {
    Ok(multipart::Part::bytes(png)
        .file_name(format!("rotoisfun-{}.png", uuid::Uuid::new_v4()))
        .mime_str("image/png")?)
}

/// One deadline covers upload, inference, any polling and download.
pub(super) struct FrameRequest<'a> {
    pub client: &'a Client,
    pub url: &'a Url,
    pub deadline: Instant,
}

impl FrameRequest<'_> {
    pub(super) fn remaining(&self) -> Result<Duration> {
        self.deadline
            .checked_duration_since(Instant::now())
            .context("inference timeout")
    }

    pub(super) fn send(&self, request: RequestBuilder, cap: usize) -> Result<Vec<u8>> {
        let response = request
            .timeout(self.remaining()?)
            .send()
            .map_err(reqwest::Error::without_url)?;
        // Never echo response bodies. Servers may include credentials,
        // workflow text or private diagnostics in error payloads.
        let status = response.status();
        ensure!(status.is_success(), "backend HTTP {}", status.as_u16());
        ensure!(
            response.content_length().is_none_or(|n| n <= cap as u64),
            "backend response exceeds the byte limit"
        );
        let mut bytes = Vec::new();
        response
            .take(cap as u64 + 1)
            .read_to_end(&mut bytes)
            .context("reading inference response")?;
        self.remaining()?;
        ensure!(
            bytes.len() <= cap,
            "backend response exceeds the byte limit"
        );
        Ok(bytes)
    }
}
