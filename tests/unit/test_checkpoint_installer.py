import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from scripts import install_checkpoint


def sha(data):
    return hashlib.sha256(data).hexdigest()


class CheckpointInstallerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        (self.root/'configs').mkdir()
        (self.root/'assets').mkdir()
        self.payload = b'tiny synthetic checkpoint fixture'
        member = 'external/knitnet/knitnet_generator_36M.pt'
        self.target = self.root/member
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, 'w') as bundle:
            bundle.writestr(member, self.payload)
        self.archive = archive.getvalue()
        name = 'knitnet_generator_36M.zip.part-01'
        self.part = self.root/'assets'/name
        self.part.write_bytes(self.archive)
        (self.root/'configs/checkpoint.json').write_text(json.dumps({
            'path': member, 'sha256': sha(self.payload),
        }))
        (self.root/'assets/assets.json').write_text(json.dumps({
            'knitnet_generator_36M.zip': {'sha256':sha(self.archive),
                'parts':[{'name':name,'sha256':sha(self.archive)}]},
        }))
        self.patch = patch.object(install_checkpoint, 'ROOT', self.root)
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def test_verified_installation_and_repeat(self):
        install_checkpoint.main()
        self.assertEqual(self.target.read_bytes(), self.payload)
        install_checkpoint.main()
        self.assertEqual(self.target.read_bytes(), self.payload)

    def test_existing_different_checkpoint_is_preserved(self):
        self.target.parent.mkdir(parents=True)
        self.target.write_bytes(b'existing model')
        with self.assertRaisesRegex(RuntimeError, 'refusing to overwrite'):
            install_checkpoint.main()
        self.assertEqual(self.target.read_bytes(), b'existing model')

    def test_corrupt_download_does_not_block_corrected_install(self):
        self.part.write_bytes(b'bad download')
        with self.assertRaisesRegex(RuntimeError, 'checksum mismatch'):
            install_checkpoint.main()
        self.assertFalse(self.target.exists())
        self.part.write_bytes(self.archive)
        install_checkpoint.main()
        self.assertEqual(self.target.read_bytes(), self.payload)

    def test_missing_storage_link_fails_closed(self):
        try:
            (self.root/'external').symlink_to(self.root/'unmounted', target_is_directory=True)
        except OSError:
            self.skipTest('Creating symlinks is unavailable on this platform')
        with self.assertRaisesRegex(RuntimeError, 'storage link is unavailable'):
            install_checkpoint.main()
        self.assertFalse((self.root/'unmounted').exists())
