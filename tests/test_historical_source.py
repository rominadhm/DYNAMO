"""Exercise validation without executing or writing archive source."""

from hashlib import sha256
from io import BytesIO
import unittest
from unittest.mock import patch
import warnings
from zipfile import ZipFile

from experiments import _historical_source as source


def source_zip(*members):
    content = BytesIO()
    with warnings.catch_warnings(), ZipFile(content, "w") as archive:
        warnings.simplefilter("ignore", UserWarning)
        for name, data in members:
            archive.writestr(name, data)
    return content


class HistoricalSourceTest(unittest.TestCase):
    def test_accepts_only_pinned_source_bytes(self):
        good = b"original"
        with patch.multiple(source, SOURCE_SIZE=len(good), SOURCE_SHA256=sha256(good).hexdigest()):
            archive = source_zip((source.SOURCE_MEMBER, good))
            self.assertEqual(source.load_verified_source(archive), good)
            for bad in (b"tampered", b"wrong size"):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    source.load_verified_source(source_zip((source.SOURCE_MEMBER, bad)))

    def test_rejects_wrong_duplicate_or_extra_source_members(self):
        good = b"a"
        wanted = (source.SOURCE_MEMBER, good)
        groups = [
            (("../escape.py", good),),
            (wanted, wanted),
            (wanted, ("other.PY", good)),
        ]
        with patch.object(source, "SOURCE_SIZE", len(good)):
            for members in groups:
                with self.subTest(members=members), self.assertRaises(ValueError):
                    source.load_verified_source(source_zip(*members))
