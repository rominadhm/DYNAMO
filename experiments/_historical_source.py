"""Load the original source snapshot used by both specialist experiments."""

import hashlib
import zipfile

SOURCE_MEMBER = (
    "DYNAMO_F1_F6_FinalAblation_5x5_DevelopmentOOF_V1_2_FINAL_AUDITED_CODE/"
    "DYNAMO_F1_F6_FinalAblation_5x5_DevelopmentOOF_V1_2_FINAL_AUDITED.py"
)
SOURCE_SIZE = 245_859
SOURCE_SHA256 = "91c7c89cd7ee1af9dcd293c383dd50aefdb37f1ed18ae794e0767665ef8f7ce4"


def load_verified_source(archive_path):
    """Only return the pinned source member, with a bounded read."""
    with zipfile.ZipFile(archive_path) as archive:
        members = [entry for entry in archive.infolist() if entry.filename.lower().endswith(".py")]
        if (len(members) != 1 or members[0].filename != SOURCE_MEMBER
                or members[0].file_size != SOURCE_SIZE):
            raise ValueError("Expected the original specialist Python source member and size")
        with archive.open(members[0]) as stream:
            source = stream.read(SOURCE_SIZE + 1)
    if len(source) != SOURCE_SIZE or hashlib.sha256(source).hexdigest() != SOURCE_SHA256:
        raise ValueError("Historical specialist source failed SHA-256 verification")
    return source
