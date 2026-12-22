//! 16-byte order-preserving IPv4-mapped IPv6 (`::ffff:a.b.c.d`) BKD keys and CIDR range
//! encoding.
//!
//! Uses only `std::net::{IpAddr, Ipv4Addr, Ipv6Addr}` — zero external dependencies and strictly
//! safe Rust.

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};

use crate::bkd::format::BkdError;
use crate::bkd::keys::BKD_KEY_BYTES_16;

/// Encodes an IPv4 or IPv6 address into a 16-byte big-endian order-preserving BKD key.
///
/// IPv4 addresses are mapped into the RFC 4291 IPv4-mapped IPv6 space (`::ffff:a.b.c.d`),
/// so all IPv4 and IPv6 addresses live in a single unified 16-byte sortable domain.
#[must_use]
#[inline]
pub const fn encode_ip_key(addr: IpAddr) -> [u8; BKD_KEY_BYTES_16] {
    match addr {
        IpAddr::V4(v4) => v4.to_ipv6_mapped().octets(),
        IpAddr::V6(v6) => v6.octets(),
    }
}

/// Decodes a 16-byte big-endian key produced by [`encode_ip_key`] back to [`IpAddr`].
///
/// Keys in the IPv4-mapped IPv6 range (`::ffff:0:0/96`) decode back to [`IpAddr::V4`];
/// all other keys decode to [`IpAddr::V6`].
#[must_use]
#[inline]
pub const fn decode_ip_key(bytes: [u8; BKD_KEY_BYTES_16]) -> IpAddr {
    let v6 = Ipv6Addr::from_bits(u128::from_be_bytes(bytes));
    match v6.to_ipv4_mapped() {
        Some(v4) => IpAddr::V4(v4),
        None => IpAddr::V6(v6),
    }
}

/// Closed 16-byte order-preserving IP address range `[min, max]` for BKD queries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct IpRange {
    /// Inclusive lower bound (16-byte IPv4-mapped IPv6 big-endian).
    pub min: [u8; BKD_KEY_BYTES_16],
    /// Inclusive upper bound (16-byte IPv4-mapped IPv6 big-endian).
    pub max: [u8; BKD_KEY_BYTES_16],
}

impl IpRange {
    /// Constructs a closed range `[min, max]` from pre-encoded 16-byte IP keys.
    #[must_use]
    #[inline]
    pub const fn new(min: [u8; BKD_KEY_BYTES_16], max: [u8; BKD_KEY_BYTES_16]) -> Self {
        Self { min, max }
    }

    /// Constructs a closed range `[from, to]` from [`IpAddr`] endpoints.
    #[must_use]
    #[inline]
    pub const fn from_addrs(from: IpAddr, to: IpAddr) -> Self {
        Self {
            min: encode_ip_key(from),
            max: encode_ip_key(to),
        }
    }

    /// Constructs a range matching all addresses in the given CIDR prefix.
    #[inline]
    pub fn from_cidr(addr: IpAddr, prefix_len: u8) -> Result<Self, BkdError> {
        encode_cidr_range(addr, prefix_len)
    }

    /// Constructs an exact single-address range.
    #[must_use]
    #[inline]
    pub const fn exact(addr: IpAddr) -> Self {
        let key = encode_ip_key(addr);
        Self { min: key, max: key }
    }

    /// Returns `true` if `min > max`.
    #[must_use]
    #[inline]
    pub const fn is_empty(&self) -> bool {
        u128::from_be_bytes(self.min) > u128::from_be_bytes(self.max)
    }

    /// Returns `true` if the encoded 16-byte key lies inside `[min, max]`.
    #[must_use]
    #[inline]
    pub const fn contains_key(&self, key: [u8; BKD_KEY_BYTES_16]) -> bool {
        let k = u128::from_be_bytes(key);
        k >= u128::from_be_bytes(self.min) && k <= u128::from_be_bytes(self.max)
    }

    /// Returns `true` if `addr` lies inside `[min, max]`.
    #[must_use]
    #[inline]
    pub const fn contains_addr(&self, addr: IpAddr) -> bool {
        self.contains_key(encode_ip_key(addr))
    }

    /// Parses a CIDR string such as `"192.168.1.0/24"` or `"2001:db8::/32"`.
    pub fn parse_cidr(cidr: &str) -> Result<Self, BkdError> {
        let (addr_str, prefix_str) =
            cidr.split_once('/')
                .ok_or_else(|| BkdError::InvalidCoordinate {
                    reason: format!("invalid CIDR notation '{cidr}': missing '/'"),
                })?;
        let addr: IpAddr = addr_str.parse().map_err(|e| BkdError::InvalidCoordinate {
            reason: format!("invalid IP address '{addr_str}': {e}"),
        })?;
        let prefix_len: u8 = prefix_str
            .parse()
            .map_err(|e| BkdError::InvalidCoordinate {
                reason: format!("invalid CIDR prefix '{prefix_str}': {e}"),
            })?;
        encode_cidr_range(addr, prefix_len)
    }
}

/// Encodes an IPv4 (`/0..=32`) or IPv6 (`/0..=128`) CIDR prefix into an inclusive [`IpRange`].
///
/// IPv4 prefixes are mapped into the IPv4-mapped IPv6 space (`::ffff:0:0/96`), so an IPv4 `/0`
/// covers `::ffff:0.0.0.0..=::ffff:255.255.255.255` and does not match non-mapped IPv6 addresses.
pub fn encode_cidr_range(addr: IpAddr, prefix_len: u8) -> Result<IpRange, BkdError> {
    match addr {
        IpAddr::V4(v4) => {
            if prefix_len > 32 {
                return Err(BkdError::InvalidCidrPrefix {
                    is_ipv6: false,
                    prefix_len,
                });
            }
            let ip = v4.to_bits();
            let mask: u32 = if prefix_len == 0 {
                0
            } else {
                !0u32 << (32 - prefix_len)
            };
            let min_v4 = Ipv4Addr::from_bits(ip & mask);
            let max_v4 = Ipv4Addr::from_bits((ip & mask) | !mask);
            Ok(IpRange {
                min: min_v4.to_ipv6_mapped().octets(),
                max: max_v4.to_ipv6_mapped().octets(),
            })
        }
        IpAddr::V6(v6) => {
            if prefix_len > 128 {
                return Err(BkdError::InvalidCidrPrefix {
                    is_ipv6: true,
                    prefix_len,
                });
            }
            let ip = v6.to_bits();
            let mask: u128 = if prefix_len == 0 {
                0
            } else {
                !0u128 << (128 - prefix_len)
            };
            let min_v6 = Ipv6Addr::from_bits(ip & mask);
            let max_v6 = Ipv6Addr::from_bits((ip & mask) | !mask);
            Ok(IpRange {
                min: min_v6.octets(),
                max: max_v6.octets(),
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ip_keys_round_trip_and_preserve_order() {
        let addrs: [IpAddr; 8] = [
            IpAddr::V6(Ipv6Addr::UNSPECIFIED),
            IpAddr::V6(Ipv6Addr::LOCALHOST),
            IpAddr::V4(Ipv4Addr::new(0, 0, 0, 0)),
            IpAddr::V4(Ipv4Addr::new(10, 0, 0, 1)),
            IpAddr::V4(Ipv4Addr::new(127, 0, 0, 1)),
            IpAddr::V4(Ipv4Addr::new(192, 168, 1, 255)),
            IpAddr::V4(Ipv4Addr::new(255, 255, 255, 255)),
            IpAddr::V6("2001:db8::1".parse().unwrap()),
        ];

        for pair in addrs.windows(2) {
            let a = encode_ip_key(pair[0]);
            let b = encode_ip_key(pair[1]);
            assert!(
                a < b,
                "expected {:?} < {:?} for {:?}",
                pair[0],
                pair[1],
                pair
            );
            assert_eq!(decode_ip_key(a), pair[0]);
            assert_eq!(decode_ip_key(b), pair[1]);
        }
    }

    #[test]
    fn cidr_ranges_ipv4_and_ipv6() {
        let v4_24 = encode_cidr_range(IpAddr::V4(Ipv4Addr::new(192, 168, 1, 42)), 24).unwrap();
        assert!(v4_24.contains_addr("192.168.1.0".parse().unwrap()));
        assert!(v4_24.contains_addr("192.168.1.255".parse().unwrap()));
        assert!(!v4_24.contains_addr("192.168.2.0".parse().unwrap()));
        assert!(!v4_24.contains_addr("2001:db8::1".parse().unwrap()));

        let v4_0 = encode_cidr_range(IpAddr::V4(Ipv4Addr::new(10, 0, 0, 1)), 0).unwrap();
        assert!(v4_0.contains_addr("0.0.0.0".parse().unwrap()));
        assert!(v4_0.contains_addr("255.255.255.255".parse().unwrap()));
        assert!(!v4_0.contains_addr("::1".parse().unwrap()));

        let v4_32 = encode_cidr_range(IpAddr::V4(Ipv4Addr::new(10, 20, 30, 40)), 32).unwrap();
        assert_eq!(v4_32.min, v4_32.max);
        assert!(v4_32.contains_addr("10.20.30.40".parse().unwrap()));
        assert!(!v4_32.contains_addr("10.20.30.41".parse().unwrap()));

        let v6_32 = encode_cidr_range("2001:db8:abcd::1".parse().unwrap(), 32).unwrap();
        assert!(v6_32.contains_addr("2001:db8::".parse().unwrap()));
        assert!(v6_32.contains_addr("2001:db8:ffff:ffff:ffff:ffff:ffff:ffff".parse().unwrap()));
        assert!(!v6_32.contains_addr("2001:db9::".parse().unwrap()));

        let v6_0 = encode_cidr_range("::1".parse().unwrap(), 0).unwrap();
        assert_eq!(v6_0.min, [0u8; 16]);
        assert_eq!(v6_0.max, [0xFFu8; 16]);

        let v6_128 = encode_cidr_range("fe80::1".parse().unwrap(), 128).unwrap();
        assert_eq!(v6_128.min, v6_128.max);

        assert!(matches!(
            encode_cidr_range("10.0.0.1".parse().unwrap(), 33),
            Err(BkdError::InvalidCidrPrefix {
                is_ipv6: false,
                prefix_len: 33
            })
        ));
        assert!(matches!(
            encode_cidr_range("::1".parse().unwrap(), 129),
            Err(BkdError::InvalidCidrPrefix {
                is_ipv6: true,
                prefix_len: 129
            })
        ));
    }
}
