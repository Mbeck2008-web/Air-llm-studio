"""Offline tests for public webpage URL validation."""

from __future__ import annotations

import unittest
from unittest.mock import patch

from airllm_studio.tools.web_fetch import _validate_public_url


class TestPublicUrlValidation(unittest.TestCase):
    def test_rejects_non_http_local_and_reserved_hosts(self):
        urls = (
            "file:///etc/passwd",
            "ftp://example.com",
            "http://127.0.0.1/",
            "http://10.0.0.1/",
            "http://192.168.1.1/",
            "http://[::1]/",
            "http://localhost/",
            "https://user:pass@example.com/",
        )
        for url in urls:
            with self.subTest(url=url):
                with self.assertRaises(ValueError):
                    _validate_public_url(url)

    def test_rejects_dns_names_resolving_to_private_addresses(self):
        records = [(None, None, None, None, ("192.168.0.10", 443))]
        with patch("airllm_studio.tools.web_fetch.socket.getaddrinfo", return_value=records):
            with self.assertRaises(ValueError):
                _validate_public_url("https://public-looking.example/")

    def test_rejects_dns_names_resolving_to_loopback(self):
        records = [(None, None, None, None, ("127.0.0.1", 443))]
        with patch("airllm_studio.tools.web_fetch.socket.getaddrinfo", return_value=records):
            with self.assertRaises(ValueError):
                _validate_public_url("https://public-looking.example/")


if __name__ == "__main__":
    unittest.main()
