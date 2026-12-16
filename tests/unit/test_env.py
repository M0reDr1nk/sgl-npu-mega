"""Typed environment-variable parsing."""

import os
import unittest
from unittest.mock import patch

from sgl_npu_mega.integration.env import env_flag, env_int, warmup_enabled


class EnvFlagTests(unittest.TestCase):
    def test_warmup_preserves_legacy_opt_out_values(self):
        for value in ("0", " Off ", "FALSE", "no", "n", "", "invalid"):
            with self.subTest(value=value), patch.dict(os.environ, TEST_FLAG=value):
                self.assertEqual(warmup_enabled("TEST_FLAG"), value in ("n", "", "invalid"))

    def test_operator_flags_use_shared_parser(self):
        from sgl_npu_mega._env import env_flag as parse

        self.assertIs(parse, env_flag)
        for name in ("MK_CACHE_LOCKFREE", "MK_PKI_FLAG_DRAIN"):
            for token in ("0", "OFF", "false", "no", " n "):
                with patch.dict(os.environ, {name: token}):
                    self.assertFalse(parse(name, default=True))
        with patch.dict(os.environ, {"MK_PKI_FLAG_DRAIN": "maybe"}), self.assertRaisesRegex(ValueError, "MK_PKI_FLAG_DRAIN"):
            parse("MK_PKI_FLAG_DRAIN", default=True, strict=True)

    def test_defaults_when_unset_or_empty(self):
        for env in ({}, {"TEST_FLAG": ""}, {"TEST_FLAG": "   "}):
            with self.subTest(env=env), patch.dict(os.environ, env, clear=True):
                self.assertTrue(env_flag("TEST_FLAG", default=True))
                self.assertFalse(env_flag("TEST_FLAG"))

    def test_truthy_and_falsy_spellings(self):
        for value in ("1", "true", "TRUE", "yes", "y", "on", " on "):
            with self.subTest(value=value), patch.dict(
                os.environ, {"TEST_FLAG": value}, clear=True
            ):
                self.assertTrue(env_flag("TEST_FLAG"))
        for value in ("0", "false", "FALSE", "no", "n", "off", " off "):
            with self.subTest(value=value), patch.dict(
                os.environ, {"TEST_FLAG": value}, clear=True
            ):
                self.assertFalse(env_flag("TEST_FLAG"))

    def test_invalid_value_is_lenient_by_default(self):
        with patch.dict(os.environ, {"TEST_FLAG": "maybe"}, clear=True):
            self.assertTrue(env_flag("TEST_FLAG", default=True))
            self.assertFalse(env_flag("TEST_FLAG"))

    def test_invalid_value_can_raise(self):
        with patch.dict(os.environ, {"TEST_FLAG": "maybe"}, clear=True):
            with self.assertRaisesRegex(ValueError, "TEST_FLAG"):
                env_flag("TEST_FLAG", strict=True)


class EnvIntTests(unittest.TestCase):
    def test_defaults_when_unset_or_empty(self):
        for env in ({}, {"TEST_INT": ""}, {"TEST_INT": "   "}):
            with self.subTest(env=env), patch.dict(os.environ, env, clear=True):
                self.assertEqual(env_int("TEST_INT", default=7), 7)

    def test_parses_whitespace_and_sign(self):
        for value, expected in (("42", 42), (" 42 ", 42), ("+3", 3), ("0", 0)):
            with self.subTest(value=value), patch.dict(
                os.environ, {"TEST_INT": value}, clear=True
            ):
                self.assertEqual(env_int("TEST_INT"), expected)

    def test_bounds(self):
        with patch.dict(os.environ, {"TEST_INT": "-1"}, clear=True):
            self.assertEqual(env_int("TEST_INT", default=9, minimum=0), 9)
            with self.assertRaisesRegex(ValueError, ">= 0"):
                env_int("TEST_INT", minimum=0, strict=True)
        with patch.dict(os.environ, {"TEST_INT": "9"}, clear=True):
            self.assertEqual(env_int("TEST_INT", default=3, maximum=8), 3)
            with self.assertRaisesRegex(ValueError, "<= 8"):
                env_int("TEST_INT", maximum=8, strict=True)

    def test_non_integer_can_raise(self):
        with patch.dict(os.environ, {"TEST_INT": "1x"}, clear=True):
            with self.assertRaisesRegex(ValueError, "TEST_INT"):
                env_int("TEST_INT", strict=True)


if __name__ == "__main__":
    unittest.main()
