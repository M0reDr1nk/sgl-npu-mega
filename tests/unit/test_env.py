"""Typed environment-variable parsing."""

import os
import unittest
from unittest.mock import patch

from sgl_npu_mega.integration.env import env_choice, env_flag, env_int, warmup_enabled


class EnvFlagTests(unittest.TestCase):
    def test_warmup_uses_env_flag_semantics(self):
        for value in ("0", " Off ", "FALSE", "no", "n"):
            with self.subTest(value=value), patch.dict(os.environ, TEST_FLAG=value):
                self.assertFalse(warmup_enabled("TEST_FLAG"))
        for value in ("", "invalid", "1", "yes"):
            with self.subTest(value=value), patch.dict(os.environ, TEST_FLAG=value):
                self.assertTrue(warmup_enabled("TEST_FLAG"))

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


class EnvChoiceTests(unittest.TestCase):
    _CHOICES = ("auto", "always", "replicated")

    def test_defaults_when_unset_or_empty(self):
        for env in ({}, {"TEST_CHOICE": ""}, {"TEST_CHOICE": "   "}):
            with self.subTest(env=env), patch.dict(os.environ, env, clear=True):
                self.assertEqual(
                    env_choice("TEST_CHOICE", default="replicated", choices=self._CHOICES),
                    "replicated",
                )

    def test_accepts_choices_case_insensitively(self):
        for value, expected in (("always", "always"), (" Always ", "always"), ("AUTO", "auto")):
            with self.subTest(value=value), patch.dict(
                os.environ, {"TEST_CHOICE": value}, clear=True
            ):
                self.assertEqual(
                    env_choice("TEST_CHOICE", default="replicated", choices=self._CHOICES),
                    expected,
                )

    def test_invalid_value_can_raise(self):
        with patch.dict(os.environ, {"TEST_CHOICE": "never"}, clear=True):
            with self.assertRaisesRegex(ValueError, "TEST_CHOICE"):
                env_choice("TEST_CHOICE", default="replicated", choices=self._CHOICES)


if __name__ == "__main__":
    unittest.main()
